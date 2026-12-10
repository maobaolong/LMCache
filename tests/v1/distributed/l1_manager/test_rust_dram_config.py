# SPDX-License-Identifier: Apache-2.0
"""Exercise the production L1 selection and storage path with either backend."""

# Standard
from threading import Event
import json
import sys
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    DRAML1ManagerConfig,
    EvictionConfig,
    get_arg_parser,
    parse_args_to_config,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager, create_l1_manager
from lmcache.v1.distributed.l1_manager.rust_dram import RustDramL1Manager
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of

_LAYOUT = MemoryLayoutDesc([torch.Size([8])], [torch.uint8])


def _settings(**options: object) -> dict[str, object]:
    return {
        "type": "DRAM",
        "tag": "test",
        "size_gb": 4096 / (1 << 30),
        "use_lazy": False,
        **options,
    }


@pytest.mark.parametrize("implementation", [None, "python", "rust"])
def test_config_selects_l1_used_by_storage_manager(
    implementation: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if implementation == "rust":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
    parser = get_arg_parser()
    settings = (
        _settings(size_gb=16384 / (1 << 30), implementation=implementation)
        if implementation is not None
        else _settings(size_gb=16384 / (1 << 30))
    )
    config = parse_args_to_config(
        parser.parse_args(
            ["--eviction-policy", "noop", "--l1-manager", json.dumps(settings)]
        )
    )
    storage = StorageManager(config)
    try:
        (l1,) = storage.l1_managers()
        expected = RustDramL1Manager if implementation == "rust" else DramL1Manager
        assert isinstance(l1, expected)
        key = ObjectKey(b"chunk", "model", 0, tags={"lmcache.tag.test": "a"})
        other = ObjectKey(b"chunk", "model", 1, object_group_id=1, cache_salt="other")
        reservations = storage.reserve_write([key, other], _LAYOUT)
        for value, obj in enumerate(reservations.values(), start=7):
            tensor = obj.raw_tensor
            assert tensor is not None
            tensor.fill_(value)
        owners = l1_owners_of(reservations)
        storage.finish_write([key, other], owners)
        with monkeypatch.context() as probe:
            if isinstance(l1, RustDramL1Manager):

                def unexpected_materialization(*args: object) -> None:
                    pytest.fail("The prefetch hit probe must only take read locks")

                probe.setattr(l1, "reserve_read", unexpected_materialization)
            task = storage.submit_prefetch_task(
                PrefetchTaskSpec(
                    key_groups=[
                        GroupedObjectKeys([key], 0, _LAYOUT, num_kv_readers=2),
                        GroupedObjectKeys([other], 1, _LAYOUT, num_kv_readers=2),
                    ],
                    allowed_l2_memory_tags=frozenset(),
                )
            )
            result = storage.query_prefetch_status(task)
        assert result is not None and result.l1_hit_count == 2
        assert result.l1_owners == owners
        assert l1.get_prefetch_locked_bytes() == 16
        with monkeypatch.context() as retrieval:
            if isinstance(l1, RustDramL1Manager):

                def unexpected_read_dict(*args: object) -> None:
                    pytest.fail("A single-manager hit should return ordered views")

                retrieval.setattr(l1, "unsafe_read", unexpected_read_dict)
            with storage.read_prefetched_results([key, other], owners) as objects:
                assert objects is not None
                assert [bytes(obj.byte_array) for obj in objects] == [
                    bytes([7]) * 8,
                    bytes([8]) * 8,
                ]
        assert all(not l1.is_key_evictable(k) for k in owners)
        storage.finish_read_prefetched([key, other], read_locks=2, l1_owners=owners)
        assert l1.get_prefetch_locked_bytes() == 0
        assert all(l1.is_key_evictable(k) for k in owners)

        missing = ObjectKey(b"absent", "model", 0)
        assert l1.reserve_read([key])[key][0] == L1Error.SUCCESS
        with storage.read_prefetched_results(
            [key, missing], {key: l1.l1_manager_id, missing: l1.l1_manager_id}
        ) as objects:
            assert objects is None
        assert l1.is_key_evictable(key)
    finally:
        storage.close()


def test_rust_prefetch_preserves_batch_order_and_key_isolation() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    l1 = create_l1_manager(
        DRAML1ManagerConfig.from_dict(
            _settings(implementation="rust", size_gb=8192 / (1 << 30)),
            EvictionConfig("noop"),
        )
    )
    assert isinstance(l1, RustDramL1Manager)
    tags = {"lmcache.tag.test": "a"}
    first = ObjectKey(b"one", "model", 0, cache_salt="scope", tags=tags)
    last = ObjectKey(b"last", "model", 0, cache_salt="scope", tags=tags)
    miss = ObjectKey(b"miss", "model", 0, cache_salt="scope", tags=tags)
    isolated = ObjectKey(b"one", "model", 0, cache_salt="other", tags=tags)
    tagged = ObjectKey(
        b"one", "model", 0, cache_salt="scope", tags={"lmcache.tag.test": "b"}
    )
    keys = [first, last]
    try:
        reserved = l1.reserve_write(keys, [False, False], _LAYOUT)
        assert all(code == L1Error.SUCCESS for code, _ in reserved.values())
        assert l1.finish_write(keys) == dict.fromkeys(keys, L1Error.SUCCESS)

        # One packed row, including a duplicate and a miss.
        assert l1.reserve_prefetch_hits([last, miss, first, last], 2) == [
            True,
            False,
            True,
            True,
        ]
        assert l1.get_prefetch_locked_bytes() == 16
        assert l1.finish_read(keys, 2) == dict.fromkeys(keys, L1Error.SUCCESS)
        assert l1.is_key_evictable(first)
        assert not l1.is_key_evictable(last)
        assert l1.finish_read([last], 2) == {last: L1Error.SUCCESS}
        assert l1.get_prefetch_locked_bytes() == 0

        # The same chunk hash may occur under different salts or tags.
        assert l1.reserve_prefetch_hits([isolated, first, tagged], 1) == [
            False,
            True,
            False,
        ]
        assert l1.finish_read([first]) == {first: L1Error.SUCCESS}
        assert l1.get_prefetch_locked_bytes() == 0

        batch = [first, last]
        assert l1.reserve_prefetch_hits(batch, 1) == [True, True]
        batch[0] = miss  # A cached native batch must not outlive the input order.
        assert l1.read_locked_views(batch) is None
        assert l1.finish_read(keys) == dict.fromkeys(keys, L1Error.SUCCESS)
    finally:
        l1.close()


@pytest.mark.cuda
@pytest.mark.skipif(
    torch_device_type != "cuda" or not torch_dev.is_available(),
    reason="requires CUDA DMA",
)
def test_rust_read_view_retains_block_during_async_cuda_copy() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    cupy = pytest.importorskip("cupy")
    l1 = create_l1_manager(
        DRAML1ManagerConfig.from_dict(
            _settings(implementation="rust"), EvictionConfig("noop")
        )
    )
    key = ObjectKey(b"cuda-copy", "model", 0)
    replacement = ObjectKey(b"other", "model", 0)
    try:
        error, writer = l1.reserve_write([key], [True], _LAYOUT)[key]
        assert error == L1Error.SUCCESS and writer is not None
        raw = writer.raw_tensor
        assert raw is not None and raw.is_pinned()
        source = torch.arange(8, dtype=torch.uint8, device=torch_device_type)
        target = torch.empty_like(source)
        raw[:8].copy_(source, non_blocking=True)
        torch_dev.current_stream().synchronize()
        del writer, raw
        assert l1.finish_write([key])[key] == L1Error.SUCCESS

        error, obj = l1.reserve_read([key])[key]
        assert error == L1Error.SUCCESS and obj is not None
        assert obj.raw_tensor is not None
        view = obj.raw_tensor[:8]
        assert view.is_pinned()
        del obj

        # A host callback keeps the stream pending until the L1 lock is gone.
        stream = cupy.cuda.Stream(non_blocking=True)
        torch_stream = torch_dev.ExternalStream(stream.ptr)
        completion = torch_dev.Event()
        resume = Event()
        stream.launch_host_func(lambda gate: gate.wait(timeout=10), resume)
        try:
            with torch_dev.stream(torch_stream):
                target.copy_(view, non_blocking=True)
                completion.record()
            assert l1.finish_read([key])[key] == L1Error.SUCCESS
            assert l1.unsafe_read([key])[key][0] == L1Error.KEY_NOT_EXIST
            assert not completion.query()
            assert l1.reserve_write([replacement], [False], _LAYOUT)[replacement] == (
                L1Error.OUT_OF_MEMORY,
                None,
            )
        finally:
            resume.set()
            stream.synchronize()

        assert completion.query()
        assert torch.equal(source, target)
        del view
        assert (
            l1.reserve_write([replacement], [False], _LAYOUT)[replacement][0]
            == L1Error.SUCCESS
        )
    finally:
        l1.close()


@pytest.mark.parametrize("prefetch_probe", [False, True])
def test_rust_retained_views_prevent_reuse_and_survive_pool_close(
    prefetch_probe: bool,
) -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    l1 = create_l1_manager(
        DRAML1ManagerConfig.from_dict(
            _settings(implementation="rust"), EvictionConfig("noop")
        )
    )
    assert isinstance(l1, RustDramL1Manager)
    key = ObjectKey(b"one", "model", 0)
    next_key = ObjectKey(b"two", "model", 0)
    try:
        error, writer = l1.reserve_write([key], [True], _LAYOUT, "prefetch")[key]
        assert error == L1Error.SUCCESS and writer is not None
        raw = writer.raw_tensor
        assert raw is not None
        raw.fill_(42)
        writer.set_used_size(4)
        del writer, raw
        if prefetch_probe:
            assert l1.finish_write([key], "prefetch") == {key: L1Error.SUCCESS}
            assert l1.reserve_prefetch_hits([key], 2) == [True]
            error, obj = l1.unsafe_read([key])[key]
        else:
            error, obj = l1.finish_write_and_reserve_read([key], 2, "prefetch")[key]
        assert error == L1Error.SUCCESS and obj is not None
        assert obj.get_l1_manager() == l1.l1_manager_id
        assert obj.get_size() == 4 and obj.get_physical_size() == 4096
        assert obj.pin() and obj.is_pinned
        assert obj.unpin() and not obj.is_pinned
        assert obj.tensor is not None and obj.tensor.tolist() == [42] * 4
        buf = obj.byte_array
        tensor = obj.raw_tensor
        assert len(buf) == 4 and tensor is not None
        del obj
        assert l1.finish_read([key])[key] == L1Error.SUCCESS
        assert l1.unsafe_read([key])[key][0] == L1Error.SUCCESS
        assert l1.finish_read([key])[key] == L1Error.SUCCESS
        assert l1.unsafe_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        assert (
            l1.reserve_write([next_key], [False], _LAYOUT)[next_key][0]
            == L1Error.OUT_OF_MEMORY
        )
        del tensor
        assert (
            l1.reserve_write([next_key], [False], _LAYOUT)[next_key][0]
            == L1Error.OUT_OF_MEMORY
        )
    finally:
        l1.close()
    assert bytes(buf) == bytes([42]) * 4
    del buf
    assert l1.get_memory_usage()[0] == 0


def test_rust_deferred_view_keeps_its_block_after_close() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    config = DRAML1ManagerConfig.from_dict(
        _settings(implementation="rust"), EvictionConfig("noop")
    )
    l1 = create_l1_manager(config)
    assert isinstance(l1, RustDramL1Manager)
    key = ObjectKey(b"held", "model", 0)
    try:
        error, obj = l1.reserve_write([key], [False], _LAYOUT)[key]
        assert error == L1Error.SUCCESS and obj is not None
        assert obj.raw_tensor is not None
        obj.raw_tensor.fill_(19)
        del obj
        assert l1.finish_write([key]) == {key: L1Error.SUCCESS}
        assert l1.reserve_prefetch_hits([key], 1) == [True]
        views = l1.read_locked_views([key])
        assert views is not None and len(views) == 1
        assert l1.finish_read([key]) == {key: L1Error.SUCCESS}
    finally:
        l1.close()
    assert l1.get_memory_usage()[0] == 4096
    (obj,) = views
    raw = obj.raw_tensor
    assert raw is not None
    derived = raw[1:4]
    del views, obj, raw
    assert derived.tolist() == [19, 19, 19]
    assert l1.get_memory_usage()[0] == 4096
    del derived
    assert l1.get_memory_usage()[0] == 0


def test_rust_abort_quarantines_a_pinned_writer() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    l1 = create_l1_manager(
        DRAML1ManagerConfig.from_dict(
            _settings(implementation="rust"), EvictionConfig("noop")
        )
    )
    key = ObjectKey(b"aborted", "model", 0)
    try:
        _, writer = l1.reserve_write([key], [False], _LAYOUT)[key]
        assert writer is not None
        writer.pin()
        del writer
        assert l1.finish_write_and_delete([key])[key] == L1Error.SUCCESS
        assert l1.report_status()["quarantined_bytes"] == 8
        assert (
            l1.reserve_write([key], [False], _LAYOUT)[key][0] == L1Error.OUT_OF_MEMORY
        )
    finally:
        l1.close()


def test_missing_extension_only_blocks_rust_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "lmcache.v1.distributed._rust_core", None)
    eviction = EvictionConfig("noop")
    config = DRAML1ManagerConfig.from_dict(_settings(), eviction)
    l1 = create_l1_manager(config)
    try:
        assert isinstance(l1, DramL1Manager)
    finally:
        l1.close()
    config.implementation = "rust"
    with pytest.raises(RuntimeError, match="LMCACHE_BUILD_RUST_CORE=1"):
        create_l1_manager(config)


def test_rust_expired_writer_releases_the_adapters_lease_on_retry() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    config = DRAML1ManagerConfig.from_dict(
        _settings(implementation="rust"), EvictionConfig("noop"), write_ttl=1
    )
    l1 = create_l1_manager(config)
    key = ObjectKey(b"retry", "model", 0)
    try:
        assert l1.reserve_write([key], [False], _LAYOUT)[key][0] == L1Error.SUCCESS
        deadline = time.monotonic() + 3
        while not l1.is_key_evictable(key) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert l1.is_key_evictable(key)
        assert l1.reserve_write([key], [False], _LAYOUT)[key][0] == L1Error.SUCCESS
    finally:
        l1.close()


@pytest.mark.parametrize(
    "options", [{"use_lazy": True}, {"shm_name": "pool"}, {"mlock": True}]
)
def test_rust_dram_rejects_unsupported_pool_options(options: dict[str, object]) -> None:
    with pytest.raises(
        ValueError, match="Rust DRAM requires a preallocated private pool"
    ):
        DRAML1ManagerConfig.from_dict(
            _settings(**{"implementation": "rust", **options}), EvictionConfig("noop")
        )
