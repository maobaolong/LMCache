# SPDX-License-Identifier: Apache-2.0
"""Cross the real gRPC request boundary with packed native keys."""

# Standard
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from queue import Queue
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.multiprocess.config import DEFAULT_COORDINATOR_CONFIG, MPServerConfig
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    ContextEntry,
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.rust_backend.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.server import _build_modules
from lmcache.v1.multiprocess.transport.server_factory import create_request_server


@pytest.mark.parametrize("tokens", [False, True])
@pytest.mark.parametrize("status_rpc", ["query", "wait"])
def test_native_request_store_lookup_retrieve_and_release(
    monkeypatch: pytest.MonkeyPatch, free_tcp_port: int, status_rpc: str, tokens: bool
) -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    config = parse_args(
        [
            "--native-request-keys",
            "--storage-manager",
            "rust",
            "--eviction-policy",
            "LRU",
            "--l1-manager",
            '{"type":"DRAM","tag":"test","size_gb":0.001,"implementation":"rust",'
            '"eviction_implementation":"rust","use_lazy":false}',
        ]
    )
    layout = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
    with ExitStack() as close:
        ctx = MPCacheServerContext(config, chunk_size=2)
        close.callback(ctx.close)
        # An unqualified lookup is ambiguous when engine registrations differ.
        engine = "a" if status_rpc == "query" else None
        if engine:
            ctx.layout_desc_registry.register(
                "model", 1, layout, 4, "blake3", engine_id="b"
            )
        ctx.layout_desc_registry.register(
            "model", 1, layout, 2, "blake3", engine_id=engine
        )
        mp_config = MPServerConfig(
            host="127.0.0.1", port=free_tcp_port, transport="grpc"
        )
        modules = _build_modules(ctx, mp_config, DEFAULT_COORDINATOR_CONFIG)
        for handler in modules:
            close.callback(handler.close)
        lookup = next(m for m in modules if isinstance(m, LookupModule))
        module = next(m for m in modules if isinstance(m, LMCacheDrivenTransferModule))
        device = MagicMock()
        device.calculate_num_blocks.return_value = 1
        device.kv_layer_groups_manager.num_object_groups = 1
        device.kv_layer_groups_manager.num_kernel_groups = 1
        group = MagicMock()
        group.kernel_group_indices = [0]
        device.kv_layer_groups_manager.object_groups = [group]
        attn = ctx.layout_desc_registry.find_attn_desc("model", 1, engine)
        device.kv_layer_groups_manager.get_attn_desc.return_value = attn
        backend = MagicMock()
        token_hasher = ctx.layout_desc_registry.get_token_hasher("model", 1, engine)
        entry = ContextEntry(
            device, "model", 1, token_hasher, event_backend=backend, engine_id=engine
        )
        monkeypatch.setattr(module, "get_and_touch_context_entry", lambda _: entry)
        monkeypatch.setattr(transfer, "torch_dev", MagicMock())
        monkeypatch.setattr(transfer, "get_layout_desc", lambda *a, **k: layout)
        monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda _, b: b)
        queued: list[int] = []
        monkeypatch.setattr(
            transfer,
            "submit_callback_to_stream",
            lambda _stream, kind, payload: (
                queued.append(payload) if kind == "finish_native_request" else None
            ),
        )
        backend.export_event.return_value = b"event"
        server = create_request_server(
            [lookup, module],
            mp_config,
        )
        server.start()
        close.callback(server.close)
        client = RequestClientFactory.create(f"grpc://127.0.0.1:{free_tcp_port}")
        close.callback(client.close)

        def read_status(request_id: str) -> int | None:
            if status_rpc == "query":
                return client.query_prefetch_status(request_id).result(timeout=5)
            return client.wait_prefetch_status(request_id, 2.0).result(timeout=5)

        def reject_object_key(*args: object, **kwargs: object) -> None:
            pytest.fail("Packed MP fast path constructed a Python ObjectKey")

        prompt = IPCCacheServerKey.from_token_ids(
            "model", 1, 0, [1, 2, 3, 4], end=4, request_id="store", cache_salt="tenant"
        )
        if not tokens:
            monkeypatch.setattr(ObjectKey, "__init__", reject_object_key)
        packed = IPCCacheServerKey.from_chunk_hashes(
            "model",
            1,
            0,
            token_hasher.compute_packed_chunk_hashes(prompt.token_bytes),
            end=4,
            request_id="store",
            cache_salt="tenant",
            request_configs=None if tokens else {"lmcache.tag.variant": "hot"},
        )
        owner = ctx.storage_manager.native_request_write_l1()
        assert owner is not None
        assert client.store(packed, 1, [[1, 2]], b"event").result(timeout=5)[1]
        assert owner.report_status()["write_locked_count"] == 2
        module._finish_native_request(queued.pop())
        assert owner.report_status()["write_locked_count"] == 0
        device.transfer_object_group.side_effect = RuntimeError("test copy failed")
        failed = replace(packed, chunk_hashes=b"c" * 32, end=2, request_id="failed")
        assert not client.store(failed, 1, [[1]], b"event").result(timeout=5)[1]
        assert owner.report_status()["write_locked_count"] == 1
        module._finish_native_request(queued.pop())
        assert owner.report_status()["write_locked_count"] == 0
        device.transfer_object_group.side_effect = None
        first = replace(
            prompt if tokens else packed, worker_id=None, request_id="first"
        )
        second = replace(first, request_id="second")
        events: list[Event] = []
        if tokens:
            publish = ctx.event_bus.publish

            def observe(event: Event) -> None:
                if event.event_type in (
                    EventType.L1_READ_RESERVED,
                    EventType.L1_READ_FINISHED,
                    EventType.SM_READ_PREFETCHED_FINISHED,
                ):
                    events.append(event)
                publish(event)

            monkeypatch.setattr(ctx.event_bus, "publish", observe)
            # A partial miss must fall back without an event or a prefix lock.
            mixed = owner.batch_from_keys(
                [
                    ObjectKey(h, "model", 0, cache_salt="tenant")
                    for h in [packed.chunk_hashes[:32], b"z" * 32]
                ]
            )
            assert not owner._try_token_batch(mixed)
            assert owner.report_status()["read_locked_count"] == 0
            assert not events
        for req in (first, second):
            client.lookup(req, 1, engine).result(timeout=5)
            assert read_status(req.request_id) == 4
            assert read_status(req.request_id) == 0

        session = ctx.session_manager.get("second")
        assert session is not None
        capture = session.get_native_read()
        assert capture is not None
        if tokens:
            assert capture.token_hashes == packed.chunk_hashes
            assert session.num_chunks_processed == 0
            # A different rank can extend the session before this retrieve.
            earlier = ctx.session_manager.get("first")
            assert earlier is not None
            old = earlier.get_native_read()
            assert old is not None and earlier.lookup_layout is not None
            extended = IPCCacheServerKey.from_token_ids(
                "model", 1, 0, [1, 2, 3, 4, 5, 6], end=6, request_id="first"
            )
            earlier.set_tokens(extended.token_bytes)
            assert not earlier.consume_token_lookup(
                replace(first, worker_id=0), old, earlier.lookup_layout, token_hasher
            )
            assert earlier.tokens == extended.token_bytes
        for _ in range(2):
            client.free_lookup_locks(first, 1, ()).result(timeout=5)
            assert owner.report_status()["read_locked_count"] == 2
        worker = replace(second, worker_id=0)
        # Delay the DMA report. Neither the stream callback nor the reply
        # may be issued until all contexts report completion.
        reports: Queue[Callable[[transfer.DMAFlushResult], None]] = Queue()
        dma = MagicMock()
        dma.flush.side_effect = lambda ok, done: reports.put(done)
        monkeypatch.setattr(transfer, "retrieve_dma_contexts", lambda: nullcontext(dma))
        response = client.retrieve(worker, 1, [[1, 2]], b"event", 0)
        done = reports.get(timeout=5)
        assert not queued
        done(transfer.DMAFlushResult.OK)
        done(transfer.DMAFlushResult.FAILED)
        assert response.result(timeout=5)[1]
        assert len(queued) == 1
        assert owner.report_status()["read_locked_count"] == 2
        ticket = queued.pop()
        module._finish_native_request(ticket)
        module._finish_native_request(ticket)
        assert owner.report_status()["read_locked_count"] == 0
        if tokens:
            assert [e.event_type for e in events] == [
                EventType.L1_READ_RESERVED,
                EventType.L1_READ_RESERVED,
                EventType.L1_READ_FINISHED,
                EventType.SM_READ_PREFETCHED_FINISHED,
                EventType.L1_READ_FINISHED,
                EventType.SM_READ_PREFETCHED_FINISHED,
            ]
            for event in events:
                field = "keys"
                if event.event_type == EventType.SM_READ_PREFETCHED_FINISHED:
                    field = "succeeded_keys"
                    assert event.key_count("failed_keys") == 0
                assert event.key_count(field) == 2
                keys = event.metadata[field]
                assert b"".join(k.chunk_hash for k in keys) == packed.chunk_hashes
                assert all(k.cache_salt == "tenant" for k in keys)
            assert session.tokens == prompt.token_bytes
            assert session.client_hashed_tokens == 0
            assert session.num_chunks_processed == 2
            assert session.chunk_hashes == []  # Still packed after RETRIEVE.
            assert session.owns_token_prefix(capture)
            if status_rpc == "query":
                # Materialize on a compatibility call, then extend the rolling hash.
                more = IPCCacheServerKey.from_token_ids(
                    "model", 1, 0, [1, 2, 3, 4, 5, 6], end=6, request_id="second"
                )
                session.update_from_key(more)
                assert not session.owns_token_prefix(capture)
                assert session.get_hashes(
                    0
                ) == token_hasher.compute_packed_chunk_hashes(more.token_bytes)
            else:
                # A completed native read needs no Python keys at session end.
                with monkeypatch.context() as patch:
                    patch.setattr(ObjectKey, "__init__", reject_object_key)
                    client.end_session(second.request_id).result(timeout=5)
        if not tokens or status_rpc == "query":
            client.end_session(second.request_id).result(timeout=5)

        # A retry covers one chunk on the engine. Releasing the retired range
        # must consume the earlier capture, not the newer lock on chunk two.
        retry = replace(first, request_id="retry")
        client.lookup(retry, 1, engine).result(timeout=5)
        assert read_status("retry") == 4
        suffix = replace(retry, start=2)
        client.lookup(suffix, 1, engine).result(timeout=5)
        assert read_status("retry") == 4
        extra_only = replace(retry, end=0, chunk_hashes=b"")
        for _ in range(2):
            client.free_lookup_locks(extra_only, 1, ((0, 4),)).result(timeout=5)
            assert owner.report_status()["read_locked_count"] == 1
        client.free_lookup_locks(suffix, 1, ()).result(timeout=5)
        assert owner.report_status()["read_locked_count"] == 0

        # A late unconfirmed DMA must pin its buffers even past lock expiry.
        late = replace(first, request_id="late")
        client.lookup(late, 1, engine).result(timeout=5)
        assert read_status("late") == 4
        pending = module.retrieve(replace(late, worker_id=0), 1, [[1, 2]], b"event")
        report = reports.get(timeout=5)
        report(transfer.DMAFlushResult.UNCONFIRMED)
        report(transfer.DMAFlushResult.OK)
        with pytest.raises(transfer.UnconfirmedDMAError):
            pending.result()
        assert not queued
        assert owner.report_status()["read_locked_count"] == 2
        assert owner.report_status()["quarantined_object_count"] == 2
