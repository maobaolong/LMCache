# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust lmcache driven transfer."""

# Standard
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from itertools import count
from typing import TYPE_CHECKING, Any, Sequence
import threading
import time

# First Party
from lmcache import torch_dev
from lmcache.v1.common.custom_types import EngineType, IPCCacheServerKey
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.utils import LayoutHints, _lmcache_nvtx_annotate
from lmcache.v1.distributed.api import (
    ObjectKey,
)
from lmcache.v1.distributed.storage_manager import L1WriteCompletion, l1_owners_of
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType, next_transfer_key
from lmcache.v1.multiprocess.deferred import Deferred
from lmcache.v1.multiprocess.engine_module import (
    EngineModule,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    ContextEntry,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule as _BaseLMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    _RetrieveCompletion as _BaseRetrieveCompletion,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    all_null_chunk_masks,
    get_layout_desc,
    logger,
)
from lmcache.v1.multiprocess.native_completion import (
    DeviceHostFuncDispatcher,
    submit_callback_to_stream,
)
from lmcache.v1.multiprocess.object_group_transfer import (
    downsample_and_stage_block_ids,
    retrieve_dma_contexts,
    split_unfull_chunk_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    UnconfirmedDMAError,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.rust_backend.dispatch import transfer_kv_per_object_group
from lmcache.v1.multiprocess.rust_backend.engine_context import MPCacheServerContext
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.ipc_wrapper import KVCache, set_fd_resolver
from lmcache.v1.platform.cache_context import create_cache_context
from lmcache.v1.platform.fd_channel import (
    FdChannelServer,
    fd_channel_path,
    is_fd_channel_supported,
)
from lmcache.v1.transport.errors import InvalidRequestError
import lmcache.lmcache_native as lmcache_native

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed._rust_core import ObjectKeyBatch
    from lmcache.v1.distributed.l1_manager.rust_dram import (
        RustDramL1Manager,
        RustTransferBatch,
    )
    from lmcache.v1.multiprocess.rust_backend.session import NativeReadCapture


@dataclass
class _NativeWrites:
    owner: "RustDramL1Manager"
    groups: "list[tuple[ObjectKeyBatch, RustTransferBatch]]"
    extra_attributes: dict[str, object] | None


@dataclass(eq=False)
class _RetrieveCompletion(_BaseRetrieveCompletion):
    native_finish: Callable[[], None] | None = None

    def finish(self, succeeded: bool) -> None:
        """Complete the retrieve: record the event behind the last kernel,
        release the read locks, publish the end event and answer.

        The only place a retrieve is completed. Any thread may call it;
        only the first call has an effect, and a later one returns once the
        first has queued its work. It does not raise: an error becomes the
        reply, and the read locks are released even if the event cannot be
        recorded.

        Args:
            succeeded: Whether the blocks will hold the cached bytes.
        """
        # The lock covers the work queued on the stream, so a second caller
        # (close failing the retrieve) returns only once that work is queued.
        # The reply is set after it, so the Deferred's callbacks run unlocked.
        with self._lock:
            cache_context, self.cache_context = self.cache_context, None
            if cache_context is None:
                return
            failure: Exception | None = None
            handle = b""
            num_tokens = 0
            try:
                with (
                    torch_dev.device(cache_context.device),
                    torch_dev.stream(cache_context.stream),
                ):
                    try:
                        self.event_backend.record_event(
                            self.event, cache_context.stream
                        )
                        handle = self.event_backend.export_event(
                            self.event, cache_context.device
                        )
                    except Exception as error:
                        logger.exception("Cannot record the completion event")
                        failure = error
                    if self.native_finish is not None:
                        self.native_finish()
                    elif self.read_completion is not None:
                        submit_callback_to_stream(
                            cache_context.cupy_stream,
                            "finish_read_by_owner",
                            self.read_completion,
                        )
                    if succeeded and failure is None:
                        num_tokens = self.tokens_if_succeeded
                    self.end_event.metadata["num_tokens"] = num_tokens
                    self.event_bus.publish_on_stream(
                        cache_context.cupy_stream, self.end_event
                    )
            except Exception as error:
                # Unanswered, the client's later requests would wait.
                logger.exception("Cannot complete the retrieve")
                failure = error
        if failure is not None:
            self.response.set_exception(failure)
            return
        if succeeded:
            logger.info(
                "Retrieved %d tokens in %.3f seconds",
                num_tokens,
                time.perf_counter() - self.started_at,
            )
        self.response.set_result((handle, succeeded))


class LMCacheDrivenTransferModule(_BaseLMCacheDrivenTransferModule):
    _ctx: MPCacheServerContext

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build unless the transfer mode excludes the LMCache-driven path."""
        mode = build_ctx.mp_config.supported_transfer_mode
        if mode == "engine_driven":
            return None
        if not isinstance(build_ctx.engine_context, MPCacheServerContext):
            raise TypeError("Native transfer requires a Rust server context")
        module = cls(
            build_ctx.engine_context,
            fd_socket_path=fd_channel_path(build_ctx.mp_config.port),
        )
        module._liveness_targets = build_ctx.liveness_targets
        build_ctx.registration_targets["register_kv_cache"] = module
        return module

    def __init__(self, ctx: MPCacheServerContext, fd_socket_path: str = "") -> None:
        self._ctx = ctx
        self._cache_contexts: dict[int, ContextEntry] = {}
        # Guards all reads/writes of _cache_contexts. The reaper mutates it
        # outside the request handlers, so register/unregister/store/retrieve and
        # report_status all serialize through this lock. Held only for dict
        # ops -- never across context creation, layout-registry calls, or
        # empty_cache (leaf-lock invariant: no thread holds two locks).
        self._lock = threading.Lock()

        # Route finish_write / finish_read_prefetched through a C++ host
        # callback so the driver thread doesn't acquire the GIL.
        self._device_host_func_dispatcher = DeviceHostFuncDispatcher()
        self._device_host_func_dispatcher.register(
            "finish_write",
            self._finish_write,
            payload_type=dict[ObjectKey, int],
        )
        self._device_host_func_dispatcher.register(
            "abort_write",
            self._abort_write,
            payload_type=dict[ObjectKey, int],
        )
        self._device_host_func_dispatcher.register(
            "finish_read_prefetched",
            self._ctx.storage_manager.finish_read_prefetched,
            payload_type=list[ObjectKey],
        )
        self._device_host_func_dispatcher.register(
            "finish_read_by_owner",
            self._ctx.storage_manager.finish_read_by_owner,
            payload_type=L1WriteCompletion,
        )
        self._device_host_func_dispatcher.register(
            "release_imported_event",
            self._release_imported_event,
            payload_type=tuple[int, int],
        )
        self._native_completion_ids = count()
        self._native_completions: dict[int, Callable[[], None]] = {}
        self._device_host_func_dispatcher.register(
            "finish_native_request", self._finish_native_request, payload_type=int
        )
        self._device_host_func_dispatcher.start()

        # None when no path is configured, the platform is unsupported, or
        # channel initialization fails. Workers without fd handles do not need it.
        self._fd_channel: FdChannelServer | None = None
        if fd_socket_path:
            if not is_fd_channel_supported():
                logger.info(
                    "Skipping the fd channel: unsupported on this platform; "
                    "KV cache IPC handles requiring POSIX fds cannot register"
                )
            else:
                try:
                    self._fd_channel = FdChannelServer(fd_socket_path)
                except OSError:
                    logger.exception(
                        "Cannot serve the fd channel at %s; workers whose KV cache "
                        "IPC handles are POSIX fds (VMM) cannot register",
                        fd_socket_path,
                    )
                else:
                    set_fd_resolver(self._fd_channel.take)

    def _finish_native_request(self, ticket: int) -> None:
        with self._lock:
            complete = self._native_completions.pop(ticket, None)
        if complete is not None:
            complete()

    def _schedule_native_completion(
        self, stream: Any, complete: Callable[[], None]
    ) -> None:
        with self._lock:
            ticket = next(self._native_completion_ids)
            self._native_completions[ticket] = complete
        submit_callback_to_stream(stream, "finish_native_request", ticket)

    @staticmethod
    def _complete_native_read(
        capture: "NativeReadCapture",
        batch: "ObjectKeyBatch",
        _buffers: "RustTransferBatch | None",
    ) -> None:
        # Keep leases alive until the stream callback, even across read TTL.
        capture.finish(batch)

    def _complete_native_writes(self, writes: _NativeWrites, commit: bool) -> None:
        for batch, objects in writes.groups:
            self._ctx.storage_manager.finish_native_write(
                writes.owner, batch, objects, commit, writes.extra_attributes
            )

    def close(self) -> None:
        """Release GPU resources owned by this module."""
        with self._lock:
            entries = list(self._cache_contexts.values())
            self._cache_contexts.clear()
        self._release_entries(entries)
        # Stop the drain thread before storage_manager.close() so any
        # in-flight completions reach a live storage manager, and after the
        # entries closed: closing one can queue a read-lock release.
        self._device_host_func_dispatcher.stop()
        with self._lock:
            self._native_completions.clear()
        if self._fd_channel is not None:
            set_fd_resolver(None)
            self._fd_channel.close()

    def store_with_chunk_mask(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_chunks: list[bool] | None = None,
        mask_object_groups: Sequence[int] | None = None,
    ) -> tuple[bytes, bool, list[bool]]:
        """Store the GPU KV cache blocks to CPU.

        Args:
            key: The IPC key for the KV cache blocks.
                Must have worker_id != None (worker store operation).
            instance_id: The GPU instance ID (such as PID).
            gpu_block_ids: GPU block IDs to store, indexed by LMCache KV
                group index.
            event_ipc_handle: The IPC handle of the event to wait on.
            skip_chunks: Optional per-chunk mask; True chunks are not stored
                (and report False in the returned mask).
            mask_object_groups: Object groups the returned mask checks; None
                checks every object group. A caller that reads only some
                groups passes those.

        Returns:
            A tuple where the first element is the IPC handle of the event
            that signals the completion of the store operation, and the second
            element indicates whether the store operation completed without a
            fatal error (not whether every requested chunk was stored; see
            Notes). The event handle is empty when no device work was submitted.
            The third element marks per chunk whether every object group in
            ``mask_object_groups`` (default: every object group) committed it.

        Raises:
            RuntimeError: If the backend does not support IPC event handles.

        Notes:
            All-or-nothing. If ``gpu_block_ids`` do not fully cover every chunk
            ``key`` resolves to for every LMCache group (e.g. a caller/protocol
            bug), a copy fails, or completion ownership is invalid, the whole
            store is skipped and nothing is committed; a subsequent retrieve misses
            and the engine recomputes. The boolean result reports whether the
            store completed without such a failure.
            On failure, reservations whose owners were captured are aborted
            on the copy stream after queued GPU writes drain. If owner capture
            fails, uncaptured reservations retain their write-TTL lifetime.
            A key addressing an unfull chunk (``key.has_unfull_chunk``) also
            stores that chunk in the same transaction; its block IDs follow
            the full chunks' in every group, and its mask entry comes last.
        """
        st = time.perf_counter()

        entry = self.get_and_touch_context_entry(instance_id)
        if entry is None:
            # The worker can reconnect to a replacement server before its next
            # registration probe. No device work was submitted in that window,
            # so return an empty completion-event handle and a terminal False
            # response instead of leaving the request future unanswered. Echoing the
            # producer handle would make the originating process import its own
            # IPC event, which is invalid on HIP.
            logger.warning(
                "Rejecting STORE for unregistered GPU instance ID %d",
                instance_id,
            )
            return b"", False, []
        cache_context = entry.cache_context
        model_name = entry.model_name
        chunk_size = entry.chunk_size
        event_backend = entry.event_backend
        if event_backend is None:
            raise RuntimeError("Registered cache context has no event backend")

        num_object_groups = cache_context.kv_layer_groups_manager.num_object_groups
        gids = list(range(num_object_groups))
        native_owner = (
            self._ctx.storage_manager.native_request_write_l1()
            if isinstance(key, IPCCacheServerKey) and key.chunk_hashes
            else None
        )
        native_batches = (
            self._ctx.resolve_native_obj_keys(
                key, gids, entry.token_hasher, entry.engine_id
            )
            if native_owner
            else None
        )
        # Repeated wire hashes use the legacy store's dictionary semantics.
        if native_batches is not None and any(
            batch.has_duplicates() for batch in native_batches
        ):
            native_batches = None
        obj_keys_per_obj_group = (
            self._ctx.resolve_obj_keys(key, gids, entry.token_hasher, entry.engine_id)
            if native_batches is None
            else []
        )
        unfull_obj_keys = (
            self._ctx.resolve_unfull_chunk_obj_keys(
                key, list(range(num_object_groups)), entry.token_hasher, entry.engine_id
            )
            if key.has_unfull_chunk(chunk_size)
            else []
        )
        num_chunks = len(
            native_batches[0]
            if native_batches is not None
            else obj_keys_per_obj_group[0]
        )
        native_writes = (
            _NativeWrites(native_owner, [], key.request_configs)
            if native_batches is not None and native_owner is not None
            else None
        )
        native_stored: list[list[bool]] = []

        # NOTE: different engine groups may have different block sizes, so
        # ``blocks_per_chunk[i]`` is the number of blocks in one chunk for
        # group ``i``.
        blocks_per_chunk = [
            cache_context.calculate_num_blocks(chunk_size, group_idx)
            for group_idx in range(
                cache_context.kv_layer_groups_manager.num_kernel_groups
            )
        ]
        gpu_block_ids, unfull_block_ids = split_unfull_chunk_block_ids(
            gpu_block_ids, blocks_per_chunk, num_chunks, bool(unfull_obj_keys)
        )

        with (
            torch_dev.device(cache_context.device),
            torch_dev.stream(cache_context.stream),
        ):
            event = event_backend.create_event(cache_context.device)

            # Fail closed: every LMCache group must have block IDs covering all
            # chunks. A short list (e.g. a caller/protocol bug) would otherwise
            # drive the transfer kernel to read out-of-bounds GPU memory, so skip
            # the whole store and commit nothing rather than caching a partial or
            # garbage entry. A later request can store it once the block IDs are
            # complete. Checked on the raw block ids, before cutting drops the
            # per-chunk blocks that sliding-window groups do not need.
            if any(
                len(group_block_ids) < num_chunks * bpc
                for group_block_ids, bpc in zip(
                    gpu_block_ids, blocks_per_chunk, strict=True
                )
            ):
                logger.warning(
                    "STORE block ID underflow for request_id=%s: each group needs "
                    "num_chunks * blocks_per_chunk block IDs for %d chunks "
                    "(per-group blocks_per_chunk=%s); skipping the store.",
                    key.request_id,
                    num_chunks,
                    blocks_per_chunk,
                )
                event_backend.record_event(event, cache_context.stream)
                return (
                    event_backend.export_event(event, cache_context.device),
                    False,
                    [],
                )

            # Chunks whose block ids are all the null block (e.g. align-mode
            # Mamba chunks holding no real state) carry no valid KV and must not
            # be committed. Computed on the raw block ids before downsampling
            # mutates them.
            null_block_id = self._ctx.null_block_id
            skipped_chunks = all_null_chunk_masks(
                gpu_block_ids,
                cache_context.kv_layer_groups_manager.object_groups,
                blocks_per_chunk,
                num_chunks,
                null_block_id,
            )

            block_ids_per_group_gpu = downsample_and_stage_block_ids(
                cache_context, gpu_block_ids
            )

            producer_event = event_backend.import_event(
                event_ipc_handle, cache_context.device
            )
            event_backend.wait_event(producer_event, cache_context.stream)
            import_token = cache_context.hold_imported_event(producer_event)
            submit_callback_to_stream(
                cache_context.cupy_stream,
                "release_imported_event",
                (instance_id, import_token),
            )

            # CPU-synchronous sentinel: a GPU store is about to be enqueued.
            # Must be published via publish() (not publish_on_stream) so the
            # drain thread sees it before MP_REQUEST_END can race MP_STORE_END.
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_STORE_SUBMITTED,
                    session_id=key.request_id,
                    metadata={"device": str(cache_context.device)},
                )
            )

            # Worker 0 only: bindings depend on token content alone, so one
            # report covers every rank's keys. Published before finish_write
            # is enqueued so the token bindings precede the write-finished
            # events on the bus.
            if (
                native_batches is None
                and key.worker_id == 0
                and self._ctx.event_bus.has_subscribers(EventType.MP_TOKENS)
            ):
                self._publish_token_bindings(key, obj_keys_per_obj_group[0], chunk_size)

            transfer_key = next_transfer_key(key.request_id)
            self._ctx.event_bus.publish_on_stream(
                cache_context.cupy_stream,
                Event(
                    event_type=EventType.MP_STORE_START,
                    session_id=key.request_id,
                    metadata={
                        "device": str(cache_context.device),
                        "engine_id": instance_id,
                        "model_name": model_name,
                        "transfer_key": transfer_key,
                    },
                ),
            )

            reserved_dict: dict[ObjectKey, MemoryObj] = {}
            all_dict: dict[ObjectKey, MemoryObj] = {}
            # Captured before any copy runs, so a failed store aborts per owner.
            l1_owners: dict[ObjectKey, int] = {}
            total_bytes: int = 0
            store_succeeded = False
            try:
                for obj_group_id in range(num_object_groups):
                    skip_mask = skipped_chunks[obj_group_id]
                    if skip_chunks is not None:
                        skip_mask = [
                            s or (i < len(skip_chunks) and skip_chunks[i])
                            for i, s in enumerate(skip_mask)
                        ]
                    layout_desc = get_layout_desc(
                        cache_context,
                        chunk_size,
                        object_group_id=obj_group_id,
                    )
                    memory_objs: Sequence[MemoryObj | None]
                    if native_batches is not None and native_writes is not None:
                        positions = [i for i, skip in enumerate(skip_mask) if not skip]
                        stored = [False] * num_chunks
                        if positions:
                            batch = native_batches[obj_group_id].select(positions)
                            objects = self._ctx.storage_manager.reserve_native_write(
                                native_writes.owner, batch, layout_desc
                            )
                            native_writes.groups.append((batch, objects))
                            memory_objs = objects.with_positions(num_chunks, positions)
                            for pos, handle in zip(
                                positions, objects.handles, strict=True
                            ):
                                if handle is not None:
                                    stored[pos] = True
                                    total_bytes += handle.used_size
                        else:
                            memory_objs = [None] * num_chunks
                        native_stored.append(stored)
                    else:
                        obj_keys = obj_keys_per_obj_group[obj_group_id]
                        keys_to_reserve = [
                            k for i, k in enumerate(obj_keys) if not skip_mask[i]
                        ]
                        reserved_dict = self._ctx.storage_manager.reserve_write(
                            keys_to_reserve, layout_desc
                        )
                        all_dict.update(reserved_dict)
                        l1_owners.update(l1_owners_of(reserved_dict))
                        if reserved_dict:
                            total_bytes += next(
                                iter(reserved_dict.values())
                            ).get_size() * len(reserved_dict)
                        # Leave absent positions in place for block indexing.
                        memory_objs = [
                            reserved_dict.get(obj_key) for obj_key in obj_keys
                        ]

                    # NOTE: batch_size must stay 1 for store.
                    cache_context.transfer_object_group(
                        block_ids_per_group_gpu,
                        memory_objs,
                        object_group_id=obj_group_id,
                        batch_size=1,
                        skip_first_n_tokens=0,
                        direction=lmcache_native.TransferDirection.D2H,
                        transfer_key=transfer_key,
                        block_ids_host=gpu_block_ids,
                    )

                if unfull_obj_keys:
                    (
                        unfull_reserved,
                        unfull_copied_bytes,
                    ) = self._store_unfull_chunk_objects(
                        cache_context,
                        key,
                        unfull_obj_keys,
                        unfull_block_ids,
                        l1_owners,
                        chunk_size,
                    )
                    all_dict.update(unfull_reserved)
                    total_bytes += unfull_copied_bytes

                store_succeeded = True
            except UnconfirmedDMAError:
                # A write may still land in the reserved slab space: keep the
                # reservations rather than abort them.
                l1_owners = {}
                if native_writes is not None:
                    for _, objects in native_writes.groups:
                        native_writes.owner.quarantine_batch(objects)
                    native_writes.groups.clear()
                raise
            except Exception:
                logger.exception("Cannot store keys due to exception")
            finally:
                event_backend.record_event(event, cache_context.stream)
                # Fail closed: commit the reserved objects only when every chunk
                # copied successfully; otherwise the whole store is skipped.
                stored_count = 0
                if native_writes is not None:
                    if store_succeeded:
                        stored_count = sum(sum(row) for row in native_stored)
                    if native_writes.groups:
                        self._schedule_native_completion(
                            cache_context.cupy_stream,
                            partial(
                                self._complete_native_writes,
                                native_writes,
                                store_succeeded,
                            ),
                        )
                else:
                    stored_count = len(all_dict) if store_succeeded else 0
                    if stored_count:
                        submit_callback_to_stream(
                            cache_context.cupy_stream, "finish_write", l1_owners
                        )
                    elif l1_owners:
                        # Abort after the partial copies drain, not at write TTL.
                        submit_callback_to_stream(
                            cache_context.cupy_stream, "abort_write", l1_owners
                        )
                if not stored_count:
                    total_bytes = 0
                    stored_chunks = 0
                elif native_writes is not None:
                    stored_chunks = sum(map(any, zip(*native_stored, strict=True)))
                else:
                    stored_chunks = sum(
                        any(keys[i] in all_dict for keys in obj_keys_per_obj_group)
                        for i in range(num_chunks)
                    )
                num_tokens = stored_chunks * chunk_size
                if (
                    stored_count
                    and unfull_obj_keys
                    and all(k in all_dict for k in unfull_obj_keys)
                ):
                    num_tokens += key.end % chunk_size
                self._ctx.event_bus.publish_on_stream(
                    cache_context.cupy_stream,
                    Event(
                        event_type=EventType.MP_STORE_END,
                        session_id=key.request_id,
                        metadata={
                            "stored_count": stored_count,
                            "device": str(cache_context.device),
                            "engine_id": instance_id,
                            "model_name": model_name,
                            "total_bytes": total_bytes,
                            "num_tokens": num_tokens,
                            "transfer_key": transfer_key,
                        },
                    ),
                )

        ed = time.perf_counter()
        if num_tokens:
            logger.info(
                "Stored %d of %d requested tokens in %.3f seconds",
                num_tokens,
                num_chunks * chunk_size
                + (key.end % chunk_size if unfull_obj_keys else 0),
                ed - st,
            )

        # A chunk is stored only when every checked object group committed
        # its key.
        mask_gids = (
            range(num_object_groups)
            if mask_object_groups is None
            else [g for g in mask_object_groups if 0 <= g < num_object_groups]
        )
        if native_writes is not None:
            stored_mask = [
                store_succeeded and all(native_stored[g][i] for g in mask_gids)
                for i in range(num_chunks)
            ]
        else:
            stored_mask = [
                store_succeeded
                and all(obj_keys_per_obj_group[g][i] in all_dict for g in mask_gids)
                for i in range(num_chunks)
            ]
        if unfull_obj_keys:
            stored_mask.append(
                store_succeeded
                and all(unfull_obj_keys[g] in all_dict for g in mask_gids)
            )
        return (
            event_backend.export_event(event, cache_context.device),
            store_succeeded,
            stored_mask,
        )

    def _create_cache_context(
        self,
        kv_caches: KVCache,
        *,
        instance_id: int,
        engine_type: EngineType,
        layout_hints: LayoutHints | None,
        engine_group_infos: Sequence[EngineGroupInfo],
        chunk_size: int,
    ) -> BaseCacheContext:
        """Build the cache context for a newly registered instance.

        ``instance_id`` is the registering instance. The default ignores it;
        a subclass can use it to look up per-instance data that its worker
        sent before registering. Overrides using the base context transfer
        implementation must pass ``object_group_transfer`` at construction.
        The caller builds the DMA contexts of whatever this returns.

        Args:
            kv_caches: Wrapped engine KV cache tensors.
            instance_id: Registering worker instance identifier.
            engine_type: Serving engine that owns the tensors.
            layout_hints: Optional engine-provided layout metadata.
            engine_group_infos: Engine-neutral KV group metadata.
            chunk_size: Effective logical tokens per LMCache chunk.

        Returns:
            The platform cache context for this registration.
        """
        return create_cache_context(
            kv_caches,
            chunk_size,
            layout_hints=layout_hints,
            engine_group_infos=engine_group_infos,
            engine_type=engine_type,
            separate_object_groups=self._ctx.separate_object_groups,
            full_sw_kv=self._ctx.full_sw_kv,
            object_group_transfer=transfer_kv_per_object_group,
        )

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
    )
    @_lmcache_nvtx_annotate
    def retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_first_n_tokens: int = 0,
    ) -> Deferred[tuple[bytes, bool]]:
        """Retrieve the CPU KV cache and put into GPU blocks.

        Args:
            key: The IPC key for the KV cache blocks.
                Must have worker_id != None (worker retrieve operation).
            instance_id: The GPU instance ID (such as PID).
            gpu_block_ids: GPU block IDs to retrieve into, indexed by LMCache
                KV group index.
            event_ipc_handle: The IPC handle of the event to wait on.
            skip_first_n_tokens: Number of tokens to skip writing at
                the start of the retrieve range. This avoids overwriting
                APC-shared GPU blocks that may be read concurrently by other
                requests.

        Returns:
            A Deferred of a tuple where the first element is the IPC handle
            of the event that signals the completion of the retrieve operation,
            and the second element indicates whether the key was successfully
            retrieved. The event handle is empty when no device work was
            submitted. It completes once all device work is queued: before
            this method returns, unless a DMA context reports later. An error
            recording the event is its exception.

        Raises:
            RuntimeError: If the backend does not support IPC event handles.

        Note:
            A key addressing an unfull chunk (``key.has_unfull_chunk``) also
            retrieves that chunk, which the lookup read-locked, in the same
            transaction; its block IDs follow the full chunks' in every group.
            ``skip_first_n_tokens`` counts from ``key.start``, so it reaches
            the unfull chunk only when the range has no full chunk (the
            engine's prefix cache already holds part of the unfull chunk).
        """
        st = time.perf_counter()

        entry = self.get_and_touch_context_entry(instance_id)
        if entry is None:
            # See store(): there is no completion event because no device work
            # was submitted. The False result lets the caller recover or
            # recompute without importing its own producer event.
            logger.warning(
                "Rejecting RETRIEVE for unregistered GPU instance ID %d",
                instance_id,
            )
            return Deferred.completed((b"", False))
        cache_context = entry.cache_context
        model_name = entry.model_name
        chunk_size = entry.chunk_size
        event_backend = entry.event_backend
        if event_backend is None:
            raise RuntimeError("Registered cache context has no event backend")

        num_object_groups = cache_context.kv_layer_groups_manager.num_object_groups
        session = (
            self._ctx.session_manager.get(key.request_id)
            if isinstance(key, IPCCacheServerKey)
            else None
        )
        capture = session.get_native_read() if session is not None else None
        native_batch = None
        if capture is not None and num_object_groups == 1:
            batches = self._ctx.resolve_native_obj_keys(
                key, [0], entry.token_hasher, entry.engine_id
            )
            if batches is None and not key.chunk_hashes:
                (legacy,) = self._ctx.resolve_obj_keys(
                    key, [0], entry.token_hasher, entry.engine_id
                )
                batches = [capture.owner.batch_from_keys(legacy)]
            start = key.start // chunk_size
            if batches is None or not capture.match(batches[0], start):
                raise InvalidRequestError("RETRIEVE does not match the native lookup")
            native_batch = batches[0]
        obj_keys_per_obj_group = (
            self._ctx.resolve_obj_keys(
                key, list(range(num_object_groups)), entry.token_hasher, entry.engine_id
            )
            if native_batch is None
            else []
        )
        unfull_obj_keys = (
            self._ctx.resolve_unfull_chunk_obj_keys(
                key, list(range(num_object_groups)), entry.token_hasher, entry.engine_id
            )
            if key.has_unfull_chunk(chunk_size)
            else []
        )
        num_chunks = len(
            native_batch if native_batch is not None else obj_keys_per_obj_group[0]
        )

        blocks_per_chunk = [
            cache_context.calculate_num_blocks(chunk_size, group_idx)
            for group_idx in range(
                cache_context.kv_layer_groups_manager.num_kernel_groups
            )
        ]
        gpu_block_ids, unfull_block_ids = split_unfull_chunk_block_ids(
            gpu_block_ids, blocks_per_chunk, num_chunks, bool(unfull_obj_keys)
        )

        with ExitStack() as scope:
            if not scope.enter_context(entry.running_retrieve()):
                # Closed meanwhile: answer as for an unregistered instance,
                # without touching the cache context.
                logger.warning(
                    "Rejecting RETRIEVE for unregistered GPU instance ID %d",
                    instance_id,
                )
                return Deferred.completed((b"", False))
            # CPU-synchronous sentinel: a GPU retrieve is about to be enqueued.
            # Must be published via publish() (not publish_on_stream) so the
            # drain thread sees it before MP_REQUEST_END can race MP_RETRIEVE_END.
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_RETRIEVE_SUBMITTED,
                    session_id=key.request_id,
                    metadata={"device": str(cache_context.device)},
                )
            )

            transfer_key = next_transfer_key(key.request_id)
            self._ctx.event_bus.publish_on_stream(
                cache_context.cupy_stream,
                Event(
                    event_type=EventType.MP_RETRIEVE_START,
                    session_id=key.request_id,
                    metadata={
                        "device": str(cache_context.device),
                        "engine_id": instance_id,
                        "model_name": model_name,
                        "transfer_key": transfer_key,
                    },
                ),
            )
            scope.enter_context(torch_dev.device(cache_context.device))
            scope.enter_context(torch_dev.stream(cache_context.stream))
            dma_contexts = scope.enter_context(retrieve_dma_contexts())
            event = event_backend.create_event(cache_context.device)

            # Fail closed: a short block-id list would drive the transfer
            # kernel to write out-of-bounds GPU memory. Checked on the raw
            # block ids, before cutting drops the per-chunk blocks that
            # sliding-window groups do not need.
            if any(
                len(group_block_ids) < num_chunks * bpc
                for group_block_ids, bpc in zip(
                    gpu_block_ids, blocks_per_chunk, strict=True
                )
            ):
                logger.error(
                    "RETRIEVE block ID underflow for request_id=%s: each group "
                    "needs num_chunks * blocks_per_chunk block IDs for %d "
                    "chunks (per-group blocks_per_chunk=%s); skipping the "
                    "retrieve.",
                    key.request_id,
                    num_chunks,
                    blocks_per_chunk,
                )
                event_backend.record_event(event, cache_context.stream)
                return Deferred.completed(
                    (event_backend.export_event(event, cache_context.device), False)
                )

            # Cut and stage all block_ids to GPU once before the transfer
            block_ids_per_group_gpu = downsample_and_stage_block_ids(
                cache_context, gpu_block_ids
            )
            producer_event = event_backend.import_event(
                event_ipc_handle, cache_context.device
            )
            event_backend.wait_event(producer_event, cache_context.stream)
            import_token = cache_context.hold_imported_event(producer_event)
            submit_callback_to_stream(
                cache_context.cupy_stream,
                "release_imported_event",
                (instance_id, import_token),
            )

            # Per object group, the prefetch only locked the in-window suffix
            # (the last ``num_chunks_in_sw`` chunks; the whole prefix for full
            # attention, where the value is < 0). Read and transfer only those.
            # Aux (connector-private) groups are never served by the
            # std retrieve: the lookup does not lock their keys and their
            # block-id entry is a placeholder -- reading them would be an
            # unlocked read of a plane nobody consumes here.
            attn_desc = cache_context.kv_layer_groups_manager.get_attn_desc()
            skipped_groups = {
                g for g, kind in enumerate(attn_desc.group_kinds) if kind == "aux"
            }
            group_skips = [
                0 if window < 0 else max(0, num_chunks - window)
                for window in attn_desc.num_chunks_in_sw
            ]
            unfull_retained_keys = [
                obj_key
                for group, obj_key in enumerate(unfull_obj_keys)
                if group not in skipped_groups
            ]
            expected_retained = len(unfull_retained_keys) + sum(
                num_chunks - skip
                for g, skip in enumerate(group_skips)
                if g not in skipped_groups
            )

            retrieved_count = 0
            read_completion = []
            retained_keys = []
            read_owners = None
            if native_batch is None:
                read_owners = self._ctx.get_read_owners(key.request_id)
                retained_keys = [
                    obj_key
                    for group, keys in enumerate(obj_keys_per_obj_group)
                    if group not in skipped_groups
                    for obj_key in keys[group_skips[group] :]
                ] + unfull_retained_keys
                # Capture all retained locks even when a later copy fails.
                read_completion = self._ctx.storage_manager.prepare_read_completion(
                    retained_keys, read_owners
                )
            total_bytes = 0
            retrieve_succeeded = True
            native_buffers: RustTransferBatch | None = None
            native_release = (
                capture.claim(key.start // chunk_size, len(native_batch), whole=True)
                if native_batch is not None and capture is not None
                else None
            )
            try:
                for obj_group_id in range(num_object_groups):
                    if obj_group_id in skipped_groups:
                        continue
                    skip = group_skips[obj_group_id]
                    if native_batch is not None and capture is not None:
                        native_buffers = (
                            capture.owner._read_transfer_batch(
                                native_release,
                                capture.deadline,
                                capture.native_deadline,
                            )
                            if native_release is not None and len(native_release)
                            else None
                        )
                        window_objs: Sequence[MemoryObj | None] | None = native_buffers
                    else:
                        in_window_keys = obj_keys_per_obj_group[obj_group_id][skip:]
                        if unfull_obj_keys and not in_window_keys:
                            continue
                        found_keys, window_objs = self._ctx.storage_manager.unsafe_read(
                            in_window_keys, l1_owners=read_owners
                        )
                        if found_keys != in_window_keys:
                            window_objs = None
                    if not window_objs:
                        logger.error("Some keys not found during retrieve!")
                        retrieve_succeeded = False
                        break

                    # None-pad the skipped prefix so block-id slicing is unchanged.
                    memory_objs: Sequence[MemoryObj | None]
                    if native_buffers is not None:
                        total_bytes += sum(
                            handle.used_size
                            for handle in native_buffers.handles
                            if handle is not None
                        )
                        memory_objs = (
                            native_buffers.with_positions(
                                skip + len(window_objs),
                                range(skip, skip + len(window_objs)),
                            )
                            if skip
                            else native_buffers
                        )
                    else:
                        compat_objs: list[MemoryObj | None] = [None] * skip
                        compat_objs.extend(window_objs)
                        total_bytes += sum(
                            mo.get_size() for mo in window_objs if mo is not None
                        )
                        memory_objs = compat_objs
                    cache_context.transfer_object_group(
                        block_ids_per_group_gpu,
                        memory_objs,
                        object_group_id=obj_group_id,
                        batch_size=cache_context.max_batch_size,
                        skip_first_n_tokens=skip_first_n_tokens,
                        direction=lmcache_native.TransferDirection.H2D,
                        transfer_key=transfer_key,
                        block_ids_host=gpu_block_ids,
                    )
                    retrieved_count += len(window_objs)
                if retrieve_succeeded and unfull_retained_keys:
                    total_bytes += self._retrieve_unfull_chunk_objects(
                        cache_context,
                        key,
                        unfull_retained_keys,
                        [
                            group
                            for group in range(num_object_groups)
                            if group not in skipped_groups
                        ],
                        unfull_block_ids,
                        max(0, skip_first_n_tokens - num_chunks * chunk_size),
                        chunk_size,
                    )
                    retrieved_count += len(unfull_retained_keys)
            except UnconfirmedDMAError:
                # The copy may still run: keep the read locks, and raise so
                # the engine gets an error, not the completion event.
                if native_buffers is not None and capture is not None:
                    capture.owner.quarantine_batch(native_buffers)
                retained_keys = []
                retrieve_succeeded = False
                read_completion = []
                native_release = None
                raise
            except Exception:
                logger.exception("Cannot retrieve keys due to exception")
                retrieve_succeeded = False
            finally:
                completion = _RetrieveCompletion(
                    cache_context=cache_context,
                    event_backend=event_backend,
                    event=event,
                    read_completion=read_completion if retained_keys else None,
                    native_finish=(
                        partial(
                            self._schedule_native_completion,
                            cache_context.cupy_stream,
                            partial(
                                self._complete_native_read,
                                capture,
                                native_release,
                                native_buffers,
                            ),
                        )
                        if native_release is not None
                        and len(native_release)
                        and capture is not None
                        else None
                    ),
                    event_bus=self._ctx.event_bus,
                    end_event=Event(
                        event_type=EventType.MP_RETRIEVE_END,
                        session_id=key.request_id,
                        metadata={
                            "retrieved_count": retrieved_count,
                            "device": str(cache_context.device),
                            "engine_id": instance_id,
                            "model_name": model_name,
                            "cache_salt": key.cache_salt,
                            "total_bytes": total_bytes,
                            "transfer_key": transfer_key,
                        },
                    ),
                    tokens_if_succeeded=(
                        num_chunks * chunk_size
                        + (key.end % chunk_size if unfull_obj_keys else 0)
                        if retrieved_count == expected_retained
                        else 0
                    ),
                    started_at=st,
                )
                entry.add_pending_retrieve(completion)
                # finish runs once, when the last context reports: now, or
                # after this handler returned.
                try:
                    dma_contexts.flush(retrieve_succeeded, completion.finish)
                except Exception:
                    # A context that raised will not report.
                    logger.exception("Cannot flush the retrieve's DMA contexts")
                    completion.finish(False)
        return completion.response
