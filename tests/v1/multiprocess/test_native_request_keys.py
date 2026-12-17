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


@pytest.mark.parametrize("status_rpc", ["query", "wait"])
def test_native_request_store_lookup_retrieve_and_release(
    monkeypatch: pytest.MonkeyPatch, free_tcp_port: int, status_rpc: str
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
                status = client.query_prefetch_status(request_id).result(timeout=5)
                assert status.full_hit_tokens is None
                return status.restorable_hit_tokens
            return client.wait_prefetch_status(request_id, 2.0).result(timeout=5)

        def reject_object_key(*args: object, **kwargs: object) -> None:
            pytest.fail("Packed MP fast path constructed a Python ObjectKey")

        monkeypatch.setattr(ObjectKey, "__init__", reject_object_key)
        packed = IPCCacheServerKey.from_chunk_hashes(
            "model",
            1,
            0,
            [b"a" * 32, b"b" * 32],
            end=4,
            request_id="store",
            cache_salt="tenant",
            request_configs={"lmcache.tag.variant": "hot"},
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
        first = replace(packed, worker_id=None, request_id="first")
        second = replace(first, request_id="second")
        for req in (first, second):
            client.lookup(req, 1, engine).result(timeout=5)
            assert read_status(req.request_id) == 4
            assert read_status(req.request_id) == 0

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


@pytest.mark.parametrize("packed", [False, True])
def test_inline_native_read_pages(
    monkeypatch: pytest.MonkeyPatch, packed: bool
) -> None:
    """A partial inline read releases only its own locks, even on early commit."""
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    # First Party
    from lmcache.v1.common.custom_types import RegisterEngineDrivenContextPayload
    from lmcache.v1.mp_observability.event import Event, EventType
    from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
        EngineDrivenTransferModule,
    )
    from lmcache.v1.multiprocess.rust_backend.engine_context import InlineContext
    from lmcache.v1.transport.errors import InvalidRequestError
    from lmcache.v1.transport.tensor_wire import decode_tensors, encode_tensors

    config = parse_args(
        [
            "--storage-manager",
            "rust",
            "--storage-controllers",
            "rust",
            "--eviction-policy",
            "LRU",
            "--l1-manager",
            '{"type":"DRAM","tag":"test","size_gb":0.001,"implementation":"rust",'
            '"eviction_implementation":"rust","use_lazy":false}',
        ]
    )
    with ExitStack() as close:
        ctx = InlineContext(config, chunk_size=8)
        close.callback(ctx.close)
        modules = _build_modules(
            ctx,
            MPServerConfig(supported_transfer_mode="engine_driven"),
            DEFAULT_COORDINATOR_CONFIG,
        )
        for handler in modules:
            close.callback(handler.close)
        lookup = next(m for m in modules if isinstance(m, LookupModule))
        transfer_module = next(
            m for m in modules if isinstance(m, EngineDrivenTransferModule)
        )
        transfer_module.register_kv_cache_engine_driven_context(
            RegisterEngineDrivenContextPayload(
                instance_id=1,
                model_name="m",
                world_size=1,
                block_size=4,
                num_layers=2,
                hidden_dim_size=16,
                dtype_str="float32",
                use_mla=False,
                chunk_size=8,
                num_physical_slots=8,
            )
        )
        key = IPCCacheServerKey.from_token_ids(
            "m", 1, 0, list(range(24)), end=24, request_id="store"
        )
        chunks = [torch.full((2, 2, 8, 16), float(i)) for i in range(3)]
        transfer_module.prepare_store(key, 1)
        assert transfer_module.commit_store(key, 1, encode_tensors(chunks))
        lookup.end_session(key.request_id)
        if packed:
            hashes = ctx.default_token_hasher.compute_packed_chunk_hashes(
                key.token_bytes
            )
            key = replace(key, token_bytes=b"", chunk_hashes=b"".join(hashes))

        def reject(*args: object, **kwargs: object) -> None:
            pytest.fail("native inline read materialized a Python ObjectKey")

        constructor = ObjectKey.__init__
        monkeypatch.setattr(ObjectKey, "__init__", reject)
        events: list[Event] = []
        monkeypatch.setattr(ctx.event_bus, "publish", events.append)
        owner = ctx.storage_manager._inline_read_l1()
        assert owner is not None
        a, b = (replace(key, request_id=req) for req in ("a", "b"))
        for k in (a, b):
            lookup.lookup(k.no_worker_id_version(), 1)
            assert (
                lookup.query_prefetch_status(k.request_id).restorable_hit_tokens == 24
            )
        with pytest.raises(InvalidRequestError):
            transfer_module.prepare_retrieve(replace(a, cache_salt="other"), 1)
        page = transfer_module.prepare_retrieve(a, 1, chunk_count=1)
        assert page.success
        assert torch.equal(
            decode_tensors(
                page.data,
                expected_count=1,
                expected_shape=chunks[0].shape,
                expected_dtype=torch.float32,
            )[0],
            chunks[0],
        )
        assert not transfer_module.commit_retrieve(a, 1)
        lookup.free_lookup_locks(a.no_worker_id_version(), 1)
        assert owner.report_status()["read_locked_count"] == 3
        assert transfer_module.prepare_retrieve(b, 1).success
        assert transfer_module.commit_retrieve(b, 1)
        assert owner.report_status()["read_locked_count"] == 0
        lookup.end_session(a.request_id)
        lookup.end_session(b.request_id)

        def counts(kind: EventType, field: str) -> list[int]:
            return [
                event.key_count(field) for event in events if event.event_type == kind
            ]

        assert counts(EventType.L1_READ_RESERVED, "keys") == [3, 3]
        assert counts(EventType.L1_READ_FINISHED, "keys") == [1, 2, 3]
        assert counts(EventType.SM_READ_PREFETCHED_FINISHED, "succeeded_keys") == [
            1,
            2,
            3,
        ]
        monkeypatch.setattr(ObjectKey, "__init__", constructor)
        finished = [
            event
            for event in events
            if event.event_type == EventType.SM_READ_PREFETCHED_FINISHED
        ][-1]
        assert finished.metadata["failed_keys"] == []
        assert [
            k.chunk_hash for k in finished.metadata["succeeded_keys"]
        ] == ctx.default_token_hasher.compute_packed_chunk_hashes(
            IPCCacheServerKey.from_token_ids("m", 1, 0, list(range(24))).token_bytes
        )

        # A valid lookup that missed the final chunk returns a failed read
        # rather than leaking locks for the hit prefix.
        extended = IPCCacheServerKey.from_token_ids(
            "m", 1, 0, list(range(32)), end=32, request_id="partial"
        )
        lookup.lookup(extended.no_worker_id_version(), 1)
        assert lookup.query_prefetch_status("partial").restorable_hit_tokens == 24
        assert not transfer_module.prepare_retrieve(extended, 1).success
        assert owner.report_status()["read_locked_count"] == 0
        lookup.end_session("partial")


def test_native_session_preserves_only_consumed_hashes() -> None:
    """A lookup is speculative. Extending after a prompt edit must rehash its suffix."""
    core = pytest.importorskip("lmcache.v1.distributed._rust_core")
    # First Party
    from lmcache.v1.common.token_hasher import TokenHasher

    hasher = TokenHasher(2, "blake3")
    a = IPCCacheServerKey.from_token_ids("m", 1, 0, [1, 2, 3, 4, 5, 6], end=6)
    b = IPCCacheServerKey.from_token_ids("m", 1, 0, [1, 2, 7, 8, 9, 10], end=6)
    expected = b"".join(hasher.compute_packed_chunk_hashes(a.token_bytes))
    state = core.NativeSession(2, hasher.none_hash)
    assert state.lookup(a.token_bytes, 6) == expected
    assert state.committed == b""
    assert state.resolve(a.token_bytes, 2) == expected[:32]
    assert state.resolve(b.token_bytes, 6) == b"".join(
        hasher.compute_packed_chunk_hashes(b.token_bytes)
    )
    assert state.resolve(a.token_bytes, 4) == state.committed[:64]
    assert len(state.committed) == 96
    with pytest.raises(ValueError):
        state.resolve(a.token_bytes, 8)
    with pytest.raises(ValueError):
        state.lookup(a.token_bytes, 3)


def test_native_session_ignores_late_tp_prefix() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    # First Party
    from lmcache.v1.common.token_hasher import TokenHasher
    from lmcache.v1.multiprocess.rust_backend.session import Session

    hasher = TokenHasher(2, "blake3")
    session = Session("tp", hasher)
    prompt = IPCCacheServerKey.from_token_ids("m", 1, 0, [1, 2, 3, 4], end=4)
    late = IPCCacheServerKey.from_token_ids("m", 1, 0, [1, 2], end=2)
    expected = session.lookup_tokens(prompt, hasher)
    assert session.inline_hashes(late) == expected[:32]
    assert session.tokens == prompt.token_bytes
    assert session.lookup_tokens(late, hasher) == expected[:32]
    assert session.tokens == prompt.token_bytes
    assert session.inline_hashes(prompt) == expected
