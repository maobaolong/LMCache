# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust lookup."""

# Standard
from dataclasses import dataclass, replace
import threading
import time

# First Party
from lmcache.v1.common.custom_types import CHUNK_HASH_BYTES, IPCCacheServerKey
from lmcache.v1.common.token_codec import unpack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    ObjectKey,
    PrefetchHandle,
    PrefetchTaskSpec,
    _lookup_kv_ranks,
    ipc_key_to_grouped_object_keys,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.bitmap_ops.fold import fold_unfold_grouped
from lmcache.v1.distributed.rust_backend.api import ipc_key_to_native_batch
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.multiprocess.engine_context import (
    check_chunk_hash_key,
    finish_lookup_read,
)
from lmcache.v1.multiprocess.engine_module import (
    EngineModule,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.kv_load_policy import (
    KVLoadContext,
    KVLoadPolicy,
    create_kv_load_policy,
)
from lmcache.v1.multiprocess.modules.lookup import (
    _DEFAULT_LOAD_POLICY,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule as _BaseLookupModule
from lmcache.v1.multiprocess.modules.lookup import (
    _chunk_major_object_keys,
    _key_chunk_hashes,
    _key_unfull_chunk_hashes,
)
from lmcache.v1.multiprocess.modules.lookup import _PrefetchJob as _BasePrefetchJob
from lmcache.v1.multiprocess.modules.lookup import (
    logger,
    resolve_prefetched_obj_keys,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.rust_backend.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.rust_backend.session import NativeReadCapture, Session
from lmcache.v1.multiprocess.session import Session as _BaseSession
from lmcache.v1.transport.errors import InvalidRequestError


@dataclass
class _PrefetchJob(_BasePrefetchJob):
    native_read: NativeReadCapture | None = None


class LookupModule(_BaseLookupModule):
    _ctx: MPCacheServerContext

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build the lookup module; it applies to every configuration."""
        if not isinstance(build_ctx.engine_context, MPCacheServerContext):
            raise TypeError("Native lookup requires a Rust server context")
        return cls(
            build_ctx.engine_context,
            create_kv_load_policy(
                build_ctx.mp_config.kv_load_policy,
                build_ctx.mp_config.runtime_plugin_config.extra_config,
            ),
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        load_policy: KVLoadPolicy = _DEFAULT_LOAD_POLICY,
    ) -> None:
        self._ctx = ctx
        self._load_policy = load_policy
        self._prefetch_jobs = {}
        self._prefetch_job_lock = threading.Lock()
        ctx.session_manager.destroy_listeners.append(self._release_unconsumed_lookup)
        self._setup_metrics()

    @request_handler(HandlerType.BLOCKING)
    def lookup(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        engine_id: str | None = None,
    ) -> None:
        """Submit a prefix lookup.

        Hashes the key, submits a prefetch task to the storage manager,
        and registers the job under ``key.request_id`` for later polling
        via query_prefetch_status. When the KV load policy declines the
        request, no prefetch is submitted and the job reports zero hits.

        Before a prefetch that could load from an L2 adapter, publishes the
        token bindings of the looked-up chunks for cache-event subscribers.

        Args:
            key: Cache key with request_id embedded.
            tp_size: Legacy wire field; ignored (kept for payload arity).
            engine_id: Optional ID shared with the registering workers.

        Raises:
            ValueError: If ``key`` carries chunk hashes while cache events
                need token ids, or not one per complete chunk of
                ``[0, end)`` (see ``check_chunk_hash_key``).
        """
        check_chunk_hash_key(self._ctx, key)
        model_name, world_size = key.model_name, key.world_size
        for event_type in (
            EventType.MP_REQUEST_START,
            EventType.MP_LOOKUP_PREFETCH_START,
        ):
            if self._ctx.event_bus.has_subscribers(event_type):
                self._ctx.event_bus.publish(
                    Event(event_type=event_type, session_id=key.request_id)
                )

        registration = self._ctx.layout_desc_registry.get_registration(
            model_name, world_size, engine_id
        )
        if registration is None:
            logger.error(
                "No GPU context found for model %s with world size %d during lookup!",
                model_name,
                world_size,
            )
            self._register_empty_prefetch_job(
                key,
                token_hasher=self._ctx.default_token_hasher,
                early_exit_reason="no_gpu_context",
            )
            return

        token_hasher = registration.token_hasher
        chunk_size = token_hasher.chunk_size
        attn_desc = registration.attn_desc
        native_owner = (
            self._ctx.storage_manager.native_request_read_l1()
            if (
                isinstance(key, IPCCacheServerKey)
                and key.chunk_hashes
                and key.worker_id is None
                and world_size == 1
                and key.end % chunk_size == 0
                and key.start % chunk_size == 0
                and attn_desc.num_object_groups == 1
                and attn_desc.num_chunks_in_sw[0] == -1
                and attn_desc.group_kinds != ("aux",)
                and not self._ctx.event_bus.has_subscribers(EventType.MP_LOOKUP)
            )
            else None
        )
        chunk_hashes = (
            _key_chunk_hashes(token_hasher, key, end=key.end)
            if native_owner is None
            else []
        )
        num_chunks = (
            key.end // chunk_size if native_owner is not None else len(chunk_hashes)
        )
        # A prompt shorter than one chunk has no full-chunk hash. A connector
        # that loads unfull chunks still sends its unaligned length, so carry
        # on: the empty job below probes the tail stored inside chunk 0. An
        # aligned end (0 here) asks for no tail, so it returns now.
        if not num_chunks and key.end % chunk_size == 0:
            self._register_empty_prefetch_job(
                key,
                token_hasher=token_hasher,
                early_exit_reason="empty_chunk_hashes",
            )
            return

        # Chunk-aligned tokens submitted for lookup; the full-chunk prefetch
        # and the load policy work on these.
        requested_tokens = num_chunks * chunk_size
        # Sub-chunk trailing tokens past the last full chunk. A lookup that
        # probes the unfull chunk can hit them (a tail saved by
        # ``save_unfull_chunk``), so they join its hit-rate denominator; a
        # connector that does not load unfull chunks sends an aligned end,
        # which leaves none.
        unfull_tail_tokens = max(0, min(key.end, key.num_tokens) - requested_tokens)

        # Guard with has_subscribers() to avoid allocating the metadata dict
        # (including dtype/shape list comprehensions) when no subscriber is
        # listening (e.g. lookup hash logger is disabled).
        if self._ctx.event_bus.has_subscribers(EventType.MP_LOOKUP):
            layout_desc = registration.layout_desc
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_LOOKUP,
                    session_id=key.request_id,
                    metadata={
                        "request_id": key.request_id,
                        "chunk_hashes": chunk_hashes,
                        "model_name": model_name,
                        "chunk_size": chunk_size,
                        "seq_len": key.num_tokens,
                        "dtypes": [str(d) for d in layout_desc.dtypes],
                        "shapes": [list(s) for s in layout_desc.shapes],
                        # Empty for a key carrying client-computed hashes.
                        "token_ids": unpack_token_ids(key.token_bytes),
                    },
                )
            )

        # Submit one key row per (object group, kv rank), each with its own
        # attention window.
        shard_replication_desc = registration.shard_replication_desc
        session = self._ctx.session_manager.get_or_create(key.request_id, token_hasher)
        if native_owner is not None:
            session.ingest_packed_hashes(key)
        else:
            session.update_from_key(key)
        start_chunk = min(max(0, key.start // chunk_size), num_chunks)
        # The engine-covered prefix is never looked up, so it is excluded from
        # the hit-rate denominator and reported separately.
        looked_up_tokens = requested_tokens - start_chunk * chunk_size
        # The paths below that probe the unfull chunk also count its tokens,
        # so a tail hit can never push the hit rate above 1.
        probed_tokens = looked_up_tokens + unfull_tail_tokens
        session.begin_lookup(key, registration)

        group_layout_descs = registration.group_layout_descs
        if not group_layout_descs:
            logger.error(
                "No group layout descs found for model %s with world size %d "
                "during lookup!",
                model_name,
                world_size,
            )
            self._register_empty_prefetch_job(
                key,
                token_hasher=token_hasher,
                early_exit_reason="no_group_layout_descs",
            )
            return

        if not self._load_policy.should_load(
            KVLoadContext(
                request_id=key.request_id,
                model_name=model_name,
                chunk_size=chunk_size,
                num_lookup_tokens=requested_tokens,
                request_configs=key.request_configs,
            )
        ):
            # Report a miss without prefetching: nothing is fetched from L2
            # and no read lock is taken, so the engine has nothing to release.
            # requested_tokens stays non-zero so hit-rate metrics count the
            # declined tokens as unserved.
            self._register_empty_prefetch_job(
                key,
                requested_tokens=looked_up_tokens,
                token_hasher=token_hasher,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                engine_covered_chunks=start_chunk,
                early_exit_reason="load_policy_recompute",
            )
            return

        if native_owner is not None:
            batch = ipc_key_to_native_batch(
                key, key.chunk_hashes, 0, num_chunks, 0, _lookup_kv_ranks(key, 1, 1)
            )
            if not batch.has_duplicates():
                now = time.monotonic()
                native_deadline = native_owner.new_native_read_deadline()
                found = native_owner.lookup_native_prefix(batch, start_chunk)
                self._register_prefetch_job(
                    _PrefetchJob(
                        handle=PrefetchHandle(-1, key.request_id, num_chunks, now),
                        row_windows=(),
                        request_id=key.request_id,
                        requested_tokens=probed_tokens,
                        attn_desc=attn_desc,
                        start_chunk=start_chunk,
                        engine_covered_chunks=start_chunk,
                        prompt_tokens=key.num_tokens,
                        engine_hit_tokens=int(
                            (key.request_configs or {}).get(
                                "lmcache.hint.engine_computed_tokens", 0
                            )
                        ),
                        model_name=model_name,
                        cache_salt=key.cache_salt,
                        token_hasher=token_hasher,
                        native_read=NativeReadCapture(
                            native_owner,
                            batch
                            if start_chunk == 0 and found == num_chunks
                            else batch[start_chunk : start_chunk + found],
                            start_chunk,
                            key,
                            now + native_owner.config.read_ttl_seconds,
                            native_deadline,
                        ),
                    )
                )
                return
            chunk_hashes = _key_chunk_hashes(token_hasher, key, end=key.end)

        # Keep the covered prefix's recency without locking or prefetching
        # it. After the load policy, so a declined lookup leaves no trace.
        # Chunk-major, so LRU eviction drops trailing chunks of every group
        # rather than a whole object group (see _chunk_major_object_keys).
        if start_chunk:
            self._ctx.storage_manager.touch_cached_keys(
                _chunk_major_object_keys(
                    ipc_key_to_object_keys(
                        key,
                        chunk_hashes[:start_chunk],
                        list(range(attn_desc.num_object_groups)),
                        shard_replication_desc,
                    ),
                    start_chunk,
                )
            )

        # Prefetch only [start, end); status offsets hits back to absolute.
        suffix_hashes = chunk_hashes[start_chunk:]
        if not suffix_hashes:
            # Every full chunk is engine-covered, or there is none: nothing to
            # lock or prefetch. The empty job still reports the covered prefix
            # as the hit and probes the unfull chunk after it.
            self._register_empty_prefetch_job(
                key,
                requested_tokens=probed_tokens,
                token_hasher=token_hasher,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                start_chunk=start_chunk,
                engine_covered_chunks=start_chunk,
                probe_unfull_chunk=True,
            )
            return

        # The prefetch can commit chunks to L1 that this server's engine never
        # stored: copies loaded from a shared L2 or a P2P peer. Bind their
        # tokens first, as STORE does, so the cache events can announce them.
        # Without an L2 adapter nothing can be loaded.
        if (
            self._ctx.event_bus.has_subscribers(EventType.MP_TOKENS)
            and self._ctx.storage_manager.l2_adapters()
        ):
            token_ids = unpack_token_ids(key.token_bytes)
            token_offsets = [
                (start_chunk + index) * chunk_size
                for index in range(len(suffix_hashes))
            ]
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_TOKENS,
                    session_id=key.request_id,
                    metadata={
                        "chunk_hashes": suffix_hashes,
                        "token_chunks": [
                            token_ids[offset : offset + chunk_size]
                            for offset in token_offsets
                        ],
                        "token_offsets": token_offsets,
                        "parent_hashes": [
                            chunk_hashes[start_chunk - 1] if start_chunk else None,
                            *suffix_hashes[:-1],
                        ],
                    },
                )
            )

        spec = PrefetchTaskSpec(
            key_groups=ipc_key_to_grouped_object_keys(
                key,
                suffix_hashes,
                list(range(attn_desc.num_object_groups)),
                group_layout_descs,
                attn_desc,
                shard_replication_desc,
            ),
        )
        handle = self._ctx.storage_manager.submit_prefetch_task(
            spec,
            external_request_id=key.request_id,
        )
        self._register_prefetch_job(
            _PrefetchJob(
                handle=handle,
                row_windows=tuple(row.sliding_window_size for row in spec.key_groups),
                request_id=key.request_id,
                requested_tokens=probed_tokens,
                token_hasher=token_hasher,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                start_chunk=start_chunk,
                engine_covered_chunks=start_chunk,
                prompt_tokens=key.num_tokens,
                engine_hit_tokens=int(
                    (key.request_configs or {}).get(
                        "lmcache.hint.engine_computed_tokens", 0
                    )
                ),
                model_name=model_name,
                cache_salt=key.cache_salt,
                unfull_chunk_lookup_key=key,
            )
        )

    @request_handler(HandlerType.BLOCKING)
    def query_prefetch_status(
        self,
        request_id: str,
    ) -> int | None:
        """Poll the status of a prefetch job by request_id.

        Returns the hit token count when the prefetch is complete, or None
        if it is still in progress.  The job entry is automatically
        removed once a non-None result is returned (exactly-once
        semantics).

        Args:
            request_id: The external request ID passed in the lookup key.

        Returns:
            Hit tokens (int) when done, None if still in progress, 0 if the
            request_id is unknown (already completed and consumed, or
            invalid). The hit is a multiple of the chunk size unless it ends
            with an unfull chunk.
        """
        with self._prefetch_job_lock:
            job = self._prefetch_jobs.get(request_id)
        if job is None:
            logger.warning(
                "Prefetch job for request %s not found (already completed or invalid)",
                request_id,
            )
            return 0

        return self._consume_prefetch_result(job)

    @request_handler(HandlerType.BLOCKING)
    def wait_prefetch_status(
        self,
        request_id: str,
        timeout: float,
    ) -> int | None:
        """Block until a prefetch job completes, then return its hit tokens.

        Like query_prefetch_status, but waits for the daemon to publish the
        result instead of returning None while the prefetch is still in
        progress, so the caller does not have to busy-poll. The job entry is
        removed once a non-None result is returned (exactly-once semantics).

        Args:
            request_id: The external request ID passed in the lookup key.
            timeout: Maximum number of seconds to wait for the prefetch.

        Returns:
            Hit tokens (int) when done, None if the wait timed out, 0 if the
            request_id is unknown (already completed and consumed, or invalid).
        """
        with self._prefetch_job_lock:
            job = self._prefetch_jobs.get(request_id)
        if job is None:
            logger.warning(
                "Prefetch job for request %s not found (already completed or invalid)",
                request_id,
            )
            return 0

        if isinstance(job, _PrefetchJob) and job.native_read is not None:
            # The native lookup acquired its reader leases before registering
            # the job. Consume that same job, with its identity check.
            return self._consume_prefetch_result(job)
        if not self._ctx.storage_manager.wait_prefetch_status(job.handle, timeout):
            return None
        return self.query_prefetch_status(request_id)

    @request_handler(HandlerType.BLOCKING)
    def free_lookup_locks(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Release read locks acquired during lookup.

        Hashes are computed only for chunks in ``[start, end)`` to avoid
        unnecessary work on tokens outside that range.
        ``start`` and ``end`` must be aligned to ``chunk_size``; it is the
        caller's responsibility to align the boundaries as desired. An
        unaligned ``end`` releases the full chunks below it, plus the unfull
        chunk ending exactly there if the lookup locked it.

        Only the keys the prefetch actually read-locked are released: the
        key's range is floored to the current lookup's ``start``, and each
        extra range resolves against its own boundaries.

        Releases the same per-object count the lookup reserved (each
        group's :meth:`ShardReplicationDesc.num_kv_readers`).

        The release is derived from the lookup result recorded on the
        session (hit length, lock model, L1 owners). If that result has not
        been consumed yet it is handed over here first. While the prefetch
        is still running nothing is released: its locks still belong to the
        prefetch controller and expire with the read-lock TTL.

        Args:
            key: Cache key whose read locks should be released.
            tp_size: Legacy wire field; ignored (kept for payload arity).
            extra_ranges: Lock ranges left over from this request's earlier,
                abandoned lookups, as ``(start, end)`` token pairs. Each end
                must be that lookup's hit boundary, so the range resolves to
                exactly the keys it locked (sliding-window groups translate
                from the hit).

        Raises:
            ValueError: If ``key`` carries chunk hashes the server cannot use
                (see ``check_chunk_hash_key``).
        """
        if key.start >= key.end and not extra_ranges:
            return

        check_chunk_hash_key(self._ctx, key)
        session = self._ctx.session_manager.get(key.request_id)
        if session is None:
            return
        lookup_layout = (
            session.lookup_layout
            or self._ctx.layout_desc_registry.require_registration(
                key.model_name, key.world_size
            )
        )
        token_hasher = lookup_layout.token_hasher
        chunk_size = token_hasher.chunk_size
        if session.prefetch_hit_chunks < 0:
            # The lookup result has not reached the session yet (no
            # QUERY/WAIT_PREFETCH_STATUS consumed it). Hand it over now so
            # the release below sees the real hit length, lock model and L1
            # owners. While the prefetch is still running its locks belong
            # to the prefetch controller, which settles them itself in
            # _finish_request; releasing them here would double-decrement,
            # so leave them to the controller and the read-lock TTL.
            with self._prefetch_job_lock:
                job = self._prefetch_jobs.get(key.request_id)
            if job is not None and self._consume_prefetch_result(job) is None:
                logger.warning(
                    "free_lookup_locks for request %s while its prefetch is "
                    "still running; leaving its locks to the prefetch controller",
                    key.request_id,
                )
                return

        hit_chunks = session.prefetch_hit_chunks
        if hit_chunks < 0:
            # No lookup result exists (never looked up, or the session was
            # recreated after END_SESSION). L1 locks are anonymous refcounts:
            # guessing a range could strip a concurrent reader's lock.
            logger.warning(
                "free_lookup_locks for request %s without a lookup result; "
                "nothing to release",
                key.request_id,
            )
            return
        capture = session.get_native_read() if isinstance(session, Session) else None
        retired = (
            session.get_retired_native_reads() if isinstance(session, Session) else ()
        )
        if capture is not None or retired:
            packed = key.chunk_hashes or b"".join(
                _key_chunk_hashes(token_hasher, key, end=key.end)
            )
            ranks = _lookup_kv_ranks(key, 1, 1)
            release = []
            if capture is not None and key.start < key.end:
                start = min(
                    hit_chunks, max(key.start // chunk_size, capture.start_chunk)
                )
                end = max(start, min(key.end // chunk_size, hit_chunks))
                if start < end:
                    batch = ipc_key_to_native_batch(key, packed, start, end, 0, ranks)
                    if not capture.match(batch, start):
                        raise InvalidRequestError(
                            "FREE_LOOKUP_LOCKS does not match the native lookup"
                        )
                    release.append((capture, start, end))
            remaining_ranges = []
            for lo, hi in extra_ranges:
                if lo >= hi:
                    continue
                start, end = lo // chunk_size, hi // chunk_size
                for read in reversed(retired):
                    original = read.lookup_key.chunk_hashes
                    # An extra-only FREE can carry zero hashes. Its retired
                    # capture supplies the validated identity of that range.
                    overlap = min(len(packed), len(original))
                    if (
                        not read.start_chunk <= start < end
                        or end > read.start_chunk + len(read.batch)
                        or packed[:overlap] != original[:overlap]
                    ):
                        continue
                    batch = ipc_key_to_native_batch(key, original, start, end, 0, ranks)
                    if read.match(batch, start):
                        release.append((read, start, end))
                        break
                else:
                    remaining_ranges.append((lo, hi))
            if capture is not None and remaining_ranges:
                raise InvalidRequestError(
                    "FREE_LOOKUP_LOCKS has an unknown retired range"
                )
            for owner, lo, hi in release:
                owner.finish(owner.claim(lo, hi - lo))
            if capture is not None:
                return
            extra_ranges = tuple(remaining_ranges)

        # Release exactly the groups the prefetch locked (std lookup: all;
        # CB prefix leg: its prefix set) -- releasing an unlocked group
        # would drop another request's lock on the shared object key.
        lookup_key = session.lookup_ipc_key
        lock_floor = lookup_key.start if lookup_key is not None else 0
        obj_keys: list[ObjectKey] = []
        if key.start < key.end:
            # The lookup never locked below its own ``start``.
            obj_keys.extend(
                resolve_prefetched_obj_keys(
                    self._ctx,
                    replace(key, start=max(key.start, lock_floor)),
                    hit_chunks,
                    session.prefetch_locked_gids,
                    token_hasher,
                    lookup_layout,
                )
            )
        for range_start, range_end in extra_ranges:
            if range_start >= range_end:
                continue
            # An abandoned lookup's range ends at its hit boundary, so the
            # range is its own lock model: resolve with that hit, not the
            # current lookup's.
            obj_keys.extend(
                resolve_prefetched_obj_keys(
                    self._ctx,
                    replace(key, start=range_start, end=range_end),
                    range_end // chunk_size,
                    session.prefetch_locked_gids,
                    token_hasher,
                    lookup_layout,
                )
            )
        # A key ending at the unfull chunk the lookup locked releases it too.
        # The lookup's retained owners name every key it locked, so a key
        # ending anywhere else releases no unfull chunk.
        if key.has_unfull_chunk(chunk_size):
            unfull_obj_keys = self._all_object_keys(
                key,
                _key_unfull_chunk_hashes(
                    token_hasher, key, key.end // chunk_size, [key.end]
                ),
                chunk_size,
                lookup_layout,
            )
            locked_keys = session.get_prefetch_owners()
            if all(obj_key in locked_keys for obj_key in unfull_obj_keys):
                obj_keys.extend(unfull_obj_keys)
        if not obj_keys:
            return

        finish_lookup_read(
            self._ctx,
            key,
            obj_keys,
            self._ctx.get_read_owners(key.request_id),
            lookup_layout.shard_replication_desc,
        )

    @request_handler(HandlerType.BLOCKING)
    def end_session(self, request_id: str) -> None:
        """Remove the session for a finished request.

        Args:
            request_id: The request ID whose session should be removed.
        """
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_VLLM_END_SESSION,
                metadata={"request_id": request_id},
            )
        )
        session = self._ctx.session_manager.remove(request_id)
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_REQUEST_END,
                session_id=request_id,
            )
        )
        if session is None:
            logger.warning("Session %s not found, skipping touch", request_id)
            return
        if session.lookup_ipc_key is None:
            logger.warning(
                "Session %s has no lookup ipc key, skipping touch",
                request_id,
            )
            return

        native = session.get_native_read()
        if (
            native is not None
            and native.owner is self._ctx.storage_manager.native_request_read_l1()
        ):
            packed = session.get_packed_hashes()
            if packed:
                key = session.lookup_ipc_key
                batch = ipc_key_to_native_batch(
                    key,
                    packed,
                    0,
                    len(packed) // CHUNK_HASH_BYTES,
                    0,
                    _lookup_kv_ranks(key, 1, 1),
                )
                native.owner.touch_native_batch(batch)
                return

        chunk_hashes = [TokenHasher.hash_to_bytes(h) for h in session.get_hashes(0)]
        obj_keys = self._all_object_keys(
            session.lookup_ipc_key, chunk_hashes, lookup_layout=session.lookup_layout
        )
        # unified touch of all keys, which include retrieved and stored keys
        # TODO(chunxiaozheng): when l2 is enabled, the prefetched keys from l2 are temp
        #  and will be deleted after finish_read_prefetched, when we touch all keys,
        #  these keys has been deleted and will not be touched.
        self._ctx.storage_manager.touch_cached_keys(obj_keys)

    def _register_prefetch_job(self, job: _BasePrefetchJob) -> None:
        with self._prefetch_job_lock:
            previous = self._prefetch_jobs.get(job.request_id)
            self._prefetch_jobs[job.request_id] = job
        if isinstance(previous, _PrefetchJob) and previous.native_read is not None:
            read = previous.native_read
            read.finish(read.claim(read.start_chunk, len(read.batch)))

    def _consume_prefetch_result(self, job: _BasePrefetchJob) -> int | None:
        """Hand a finished prefetch result over to the request's session.

        Takes the result from the storage manager (each result is returned
        once), records the model-wide hit length, lock model and retained L1
        owners on the session, emits ``MP_LOOKUP_PREFETCH_END`` and drops the
        job. This is the only path that moves lookup state into the session,
        so ``query_prefetch_status`` and ``free_lookup_locks`` cannot disagree
        about what a lookup locked.

        Returns:
            The hit token count: the boundary of the unfull chunk read-locked
            after the hit prefix, else the hit prefix's tokens.
            None while the prefetch is still running (the job is kept so a
            later call can resolve it).
        """
        native = job.native_read if isinstance(job, _PrefetchJob) else None
        if native is not None:
            with self._prefetch_job_lock:
                if self._prefetch_jobs.get(job.request_id) is not job:
                    return 0
                del self._prefetch_jobs[job.request_id]
            if not self._ctx.event_bus.has_subscribers(
                EventType.MP_LOOKUP_PREFETCH_END
            ):
                found_count = job.start_chunk + len(native.batch)
                session = self._ctx.session_manager.get_or_create(
                    job.request_id, job.token_hasher
                )
                session.record_prefetch_result(found_count, (0,), native_read=native)
                return found_count * job.chunk_size
        result = self._ctx.storage_manager.query_prefetch_status(job.handle)
        if result is None:
            return None
        if native is not None:
            found_count = l1_found_count = len(native.batch)
        elif job.row_windows:
            found_count, _retain = fold_unfold_grouped(
                result.hit_cells, job.row_windows
            )
            l1_found_count, _l1_retain = fold_unfold_grouped(
                result.l1_hit_cells, job.row_windows
            )
        else:
            # Nothing was submitted (early exit), so nothing can be hit.
            found_count = 0
            l1_found_count = 0

        # The fold covers only the looked-up sub-range: the tier split is
        # attributed on it, so the covered prefix never counts as an L1 hit.
        l1_chunks = min(l1_found_count, found_count)
        l2_chunks = found_count - l1_chunks
        # The engine resolves the hit in absolute chunks; shift it back.
        found_count += job.start_chunk

        # Record the model-wide hit length on the session so a later
        # free_lookup_locks can reconstruct which keys the prefetch
        # read-locked (see ``unfold``: full-attention groups lock the whole
        # hit prefix, sliding-window groups only its in-window suffix).
        # The unfull chunk's owners join the full chunks', so a retrieve and
        # free_lookup_locks release it on the L1 that holds its locks.
        session = self._ctx.session_manager.get_or_create(
            job.request_id, job.token_hasher
        )
        layout = session.lookup_layout
        unfull_chunk_boundary, unfull_chunk_probes, unfull_chunk_owners = (
            self._lock_unfull_chunk(job.unfull_chunk_lookup_key, found_count, layout)
            if job.unfull_chunk_lookup_key is not None and layout is not None
            else (0, 0, {})
        )
        if native is None:
            session.record_prefetch_result(
                found_count,
                tuple(range(job.attn_desc.num_object_groups)),
                {**result.l1_owners, **unfull_chunk_owners},
            )
        else:
            session.record_prefetch_result(found_count, (0,), native_read=native)

        chunk_size = job.chunk_size
        covered_tokens = job.engine_covered_chunks * chunk_size
        # A locked unfull chunk extends the full-chunk hit up to its boundary.
        # Only its tokens past the hit prefix are added: the returned count
        # also holds the engine-covered prefix, which the hit counters exclude.
        # Unfull chunks are probed in L1 only, so the tail is an L1 hit.
        unfull_hit_tokens = (
            unfull_chunk_boundary - found_count * chunk_size
            if unfull_chunk_boundary
            else 0
        )
        l1_hit_tokens = l1_chunks * chunk_size + unfull_hit_tokens
        hit_tokens = (l1_chunks + l2_chunks) * chunk_size + unfull_hit_tokens
        # Prefix served by either cache: both ranges start at 0 and overlap in
        # the sub-chunk gap below the lookup start, so take the longer, not the sum.
        request_hit_tokens = max(job.engine_hit_tokens, covered_tokens + hit_tokens)
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_LOOKUP_PREFETCH_END,
                session_id=job.request_id,
                metadata={
                    "found_count": found_count,
                    "requested_tokens": job.requested_tokens,
                    # Hit-rate counters cover only the looked-up range; the
                    # engine-covered prefix gets its own field.
                    "apc_covered_tokens": covered_tokens,
                    "hit_tokens": hit_tokens,
                    "l1_hit_tokens": l1_hit_tokens,
                    "l2_hit_tokens": l2_chunks * chunk_size,
                    # Request-level view: the whole prompt as denominator and
                    # what the engine plus LMCache served as numerator.
                    "prompt_tokens": job.prompt_tokens,
                    "engine_hit_tokens": job.engine_hit_tokens,
                    "request_hit_tokens": request_hit_tokens,
                    "l1_hit_keys": len(native.batch)
                    if native is not None
                    else result.l1_hit_count,
                    "l2_hit_keys": result.l2_hit_count,
                    "early_exit_reason": job.early_exit_reason,
                    "unfull_chunk_boundary": unfull_chunk_boundary,
                    "unfull_chunk_probes": unfull_chunk_probes,
                    "model_name": job.model_name,
                    "cache_salt": job.cache_salt,
                },
            )
        )

        if native is None:
            with self._prefetch_job_lock:
                self._prefetch_jobs.pop(job.request_id, None)

        return unfull_chunk_boundary or found_count * chunk_size

    def _release_unconsumed_lookup(self, session: _BaseSession) -> None:
        """Drop the destroyed session's lookup job if its result was never
        queried, and release the read locks it retained.

        A queried lookup has no job left: the retrieve or FREE_LOOKUP_LOCKS
        releases it, and releasing here too could strip another reader's lock.

        Raises:
            ValueError: If locks are handed back but the session has no
                lookup key to release them with.
        """
        with self._prefetch_job_lock:
            job = self._prefetch_jobs.pop(session.request_id, None)
        if job is None:
            return
        if isinstance(job, _PrefetchJob) and job.native_read is not None:
            capture = job.native_read
            capture.finish(capture.claim(capture.start_chunk, len(capture.batch)))
            return
        l1_owners = self._ctx.storage_manager.abandon_prefetch_task(job.handle)
        if not l1_owners:
            return
        if session.lookup_ipc_key is None:
            raise ValueError(f"Session {session.request_id} has no lookup key")
        layout = session.lookup_layout
        finish_lookup_read(
            self._ctx,
            session.lookup_ipc_key,
            list(l1_owners),
            l1_owners,
            layout.shard_replication_desc if layout else None,
        )
