# SPDX-License-Identifier: Apache-2.0
"""Exercise the production L1 selection and storage path with either backend."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event
import gc
import json
import sys
import time
import weakref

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
from lmcache.v1.distributed.eviction import L1EvictionPolicy
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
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


@pytest.fixture
def l1(request: pytest.FixtureRequest) -> Iterator[RustDramL1Manager]:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    blocks = getattr(request, "param", 1)
    l1 = create_l1_manager(
        DRAML1ManagerConfig.from_dict(
            _settings(implementation="rust", size_gb=blocks * 4096 / (1 << 30)),
            EvictionConfig("noop"),
        )
    )
    assert isinstance(l1, RustDramL1Manager)
    try:
        yield l1
    finally:
        l1.close()


@pytest.mark.parametrize("implementation", [None, "rust"], ids=["default", "rust"])
def test_config_selects_l1_used_by_storage_manager(
    implementation: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if implementation == "rust":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
    parser = get_arg_parser()
    settings = _settings(size_gb=16384 / (1 << 30))
    if implementation is not None:
        settings["implementation"] = implementation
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


def test_rust_prefetch_preserves_key_isolation(l1: RustDramL1Manager) -> None:
    tags = {"lmcache.tag.test": "a"}
    first = ObjectKey(b"one", "model", 0, cache_salt="scope", tags=tags)
    isolated = ObjectKey(b"one", "model", 0, cache_salt="other", tags=tags)
    tagged = ObjectKey(
        b"one", "model", 0, cache_salt="scope", tags={"lmcache.tag.test": "b"}
    )
    assert l1.reserve_write([first], [False], _LAYOUT)[first][0] == L1Error.SUCCESS
    assert l1.finish_write([first]) == {first: L1Error.SUCCESS}
    assert l1.reserve_prefetch_hits([isolated, first, tagged], 1) == [1]
    assert l1.finish_read([first]) == {first: L1Error.SUCCESS}
    assert l1.get_prefetch_locked_bytes() == 0


@pytest.mark.cuda
@pytest.mark.skipif(
    torch_device_type != "cuda" or not torch_dev.is_available(),
    reason="requires CUDA DMA",
)
def test_rust_read_view_retains_block_during_async_cuda_copy(
    l1: RustDramL1Manager,
) -> None:
    cupy = pytest.importorskip("cupy")
    key = ObjectKey(b"cuda-copy", "model", 0)
    replacement = ObjectKey(b"other", "model", 0)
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


def test_rust_retained_views_prevent_reuse_and_survive_pool_close(
    l1: RustDramL1Manager,
) -> None:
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


def test_rust_deferred_view_keeps_its_block_after_close(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"held", "model", 0)
    try:
        error, obj = l1.reserve_write([key], [False], _LAYOUT)[key]
        assert error == L1Error.SUCCESS and obj is not None
        assert obj.raw_tensor is not None
        obj.raw_tensor.fill_(19)
        del obj
        assert l1.finish_write([key]) == {key: L1Error.SUCCESS}
        assert l1.reserve_prefetch_hits([key], 1) == [0]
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


def test_rust_abort_quarantines_a_pinned_writer(l1: RustDramL1Manager) -> None:
    key = ObjectKey(b"aborted", "model", 0)
    _, writer = l1.reserve_write([key], [False], _LAYOUT)[key]
    assert writer is not None
    writer.pin()
    del writer
    assert l1.finish_write_and_delete([key])[key] == L1Error.SUCCESS
    assert l1.report_status()["quarantined_bytes"] == 8
    assert l1.reserve_write([key], [False], _LAYOUT)[key][0] == L1Error.OUT_OF_MEMORY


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


def test_rust_expired_locks_allow_eviction_and_write_retry() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    config = DRAML1ManagerConfig.from_dict(
        _settings(implementation="rust", size_gb=8192 / (1 << 30)),
        EvictionConfig("noop"),
        read_ttl=1,
        write_ttl=1,
    )
    l1 = create_l1_manager(config)
    key = ObjectKey(b"retry", "model", 0)
    reader = ObjectKey(b"reader", "model", 0)
    try:
        assert (
            l1.reserve_write([reader], [False], _LAYOUT)[reader][0] == L1Error.SUCCESS
        )
        assert l1.finish_write_and_reserve_read([reader])[reader][0] == L1Error.SUCCESS
        assert l1.reserve_write([key], [False], _LAYOUT)[key][0] == L1Error.SUCCESS
        assert not l1.is_key_evictable(reader)
        deadline = time.monotonic() + 3
        while not l1.is_key_evictable(key) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert l1.is_key_evictable(key)
        assert l1.is_key_evictable(reader)
        assert l1.unsafe_read([reader])[reader][0] == L1Error.KEY_NOT_READABLE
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


@pytest.mark.parametrize("eviction_implementation", ["python", "queued", "rust"])
def test_storage_manager_evicts_request_suffix_first(
    eviction_implementation: str,
) -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    settings = _settings(
        implementation="rust",
        size_gb=12_288 / (1 << 30),
        eviction_implementation=eviction_implementation,
        eviction={"trigger_watermark": 0.6, "eviction_ratio": 0.5},
    )
    parser = get_arg_parser()
    config = parse_args_to_config(
        parser.parse_args(
            ["--eviction-policy", "LRU", "--l1-manager", json.dumps(settings)]
        )
    )
    storage = StorageManager(config)
    try:
        (l1,) = storage.l1_managers()
        assert isinstance(l1, RustDramL1Manager)
        observer = LRUEvictionPolicy()
        l1.register_listener(L1EvictionPolicy(observer))
        keys = [ObjectKey(chunk, "model", 0) for chunk in (b"prefix", b"suffix")]
        reservations = storage.reserve_write(keys, _LAYOUT)
        assert set(reservations) == set(keys)
        storage.finish_write(keys, l1_owners_of(reservations))
        del reservations
        deadline = time.monotonic() + 5
        while l1.get_memory_usage()[0] != 4096 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert l1.reserve_prefetch_hits(keys, 1) == [0]
        assert observer.get_eviction_candidates(2) == keys[:1]
        assert l1.finish_read(keys[:1]) == {keys[0]: L1Error.SUCCESS}
        status = storage.report_status()["l1_eviction_controllers"]["test"]
        assert status["eviction_implementation"] == eviction_implementation
    finally:
        storage.close()


@pytest.mark.parametrize(
    ("implementation", "tagged", "storage_implementation"),
    [
        pytest.param(
            mode, tagged, "python", id=f"{mode}-{'tagged' if tagged else 'legacy'}"
        )
        for mode in ("python", "rust-state", "rust")
        for tagged in (False, True)
    ]
    + [pytest.param("rust", True, "rust", id="native-orchestration")],
)
def test_storage_controllers_round_trip_through_l2(
    implementation: str, tagged: bool, storage_implementation: str
) -> None:
    if implementation != "python":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
    parser = get_arg_parser()
    args = [
        "--eviction-policy",
        "LRU",
        "--l2-adapter",
        '{"type":"mock","max_size_gb":0.01,"mock_bandwidth_gb":10.0}',
    ]
    if tagged:
        settings = _settings(
            size_gb=64 * 4096 / (1 << 30),
            implementation="rust" if implementation != "python" else "python",
        )
        args.extend(["--l1-manager", json.dumps(settings)])
    else:
        args.extend(["--l1-size-gb", "0.001"])
    if implementation != "python":
        args.extend(["--storage-controllers", implementation])
    if storage_implementation != "python":
        args.extend(["--storage-manager", storage_implementation])
    config = parse_args_to_config(parser.parse_args(args))
    storage = StorageManager(config)
    try:
        adapter_config = config.l2_adapter_config.adapters[0]
        if implementation == "rust":
            storage.delete_l2_adapter(0)
            assert storage.report_status()["num_l2_adapters"] == 0
            assert storage.add_l2_adapter(adapter_config) != 0
        (l1,) = storage.l1_managers()
        key = ObjectKey(b"stored", "model", 0)
        reservations = storage.reserve_write([key], _LAYOUT)
        assert key in reservations
        storage.finish_write([key], l1_owners_of(reservations))
        del reservations
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = storage.report_status()
            if (
                status["l2_adapters"][0]["stored_object_count"]
                and not status["store_controller"]["in_flight_task_count"]
            ):
                break
            time.sleep(0.01)
        else:
            pytest.fail("The L2 store did not complete")
        storage.clear()
        assert l1.get_memory_usage()[0] == 0
        handle = storage.submit_prefetch_task(
            PrefetchTaskSpec(key_groups=[GroupedObjectKeys([key], 0, _LAYOUT)])
        )
        assert storage.wait_prefetch_status(handle, timeout=5)
        result = storage.query_prefetch_status(handle)
        assert result is not None
        assert result.l1_hit_count == 0 and result.l2_hit_count == 1
        status = storage.report_status()
        assert status["implementation"] == storage_implementation
        assert status["store_controller"]["implementation"] == implementation
        assert status["prefetch_controller"]["implementation"] == implementation
        loop = "rust" if implementation == "rust" else "python"
        assert status["store_controller"]["loop_implementation"] == loop
        assert status["prefetch_controller"]["loop_implementation"] == loop
        storage.finish_read_prefetched([key], l1_owners=result.l1_owners)
    finally:
        storage.close()


def test_writer_defers_views_and_keeps_lease_after_close(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = ObjectKey(b"lazy", "model", 0)
    with monkeypatch.context() as probe:

        def unexpected_tensor(*args: object, **kwargs: object) -> None:
            pytest.fail("pointer-only writes must not construct a tensor")

        probe.setattr(torch, "frombuffer", unexpected_tensor)
        _, writer = l1.reserve_write([key], [False], _LAYOUT)[key]
        assert writer is not None and writer.shm_offset == 0
        assert writer.data_ptr and "meta" not in vars(writer)
        writer.set_used_size(3)
        assert writer.shm_byte_length == 3
        writer.byte_array.cast("B")[:] = b"abc"
        assert l1.finish_write([key]) == {key: L1Error.SUCCESS}
        l1.close()
    tensor = writer.raw_tensor
    assert tensor is not None
    del writer
    assert tensor[:3].tolist() == [97, 98, 99]
    assert l1.get_memory_usage()[0] == 4096
    del tensor
    assert l1.get_memory_usage()[0] == 0


def test_batch_reuse_checks_every_identity_and_never_caches_hits(
    l1: RustDramL1Manager,
) -> None:
    a, b = (ObjectKey(chunk, "model", 0) for chunk in (b"a", b"b"))
    keys = [a, b]
    batch = l1.batch_from_keys(keys)
    assert l1.batch_from_keys(keys.copy()) is batch
    keys[1] = ObjectKey(b"b", "model", 0, cache_salt="other")
    assert l1.batch_from_keys(keys)[1].cache_salt == "other"
    keys[1] = b
    assert l1.reserve_read(keys)[a][0] == L1Error.KEY_NOT_EXIST
    assert l1.reserve_write([a], [False], _LAYOUT)[a][0] == L1Error.SUCCESS
    assert l1.finish_write([a])[a] == L1Error.SUCCESS
    assert l1.reserve_read(keys)[a][0] == L1Error.SUCCESS
    assert l1.finish_read([a])[a] == L1Error.SUCCESS
    assert l1.delete([a])[a] == L1Error.SUCCESS
    assert l1.reserve_read(keys)[a][0] == L1Error.KEY_NOT_EXIST


def test_transfer_regions_preserve_holes_and_current_lengths(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"region", "model", 0)
    batch = l1.batch_from_keys([key, key])
    writers = l1.reserve_write_batch(batch, _LAYOUT, "store")
    first = writers.host_regions()[0]
    assert first is not None and first[1:] == (0, 8)
    assert not list(writers.materialized_objects())
    obj = writers[0]
    assert obj is not None
    obj.set_used_size(2)
    assert writers.host_regions() == [(obj.data_ptr, 0, 2), None]
    l1.finish_write_batch(batch, writers, "store", False, None)


def test_batch_results_keep_order_grants_and_independent_lifetimes(
    l1: RustDramL1Manager,
) -> None:
    first = ObjectKey(b"a", "model", 0, extra_attributes={"request": 1})
    alias = ObjectKey(b"a", "model", 0, extra_attributes={"request": 2})
    missing = ObjectKey(b"b", "model", 0)
    l1.reserve_write([first], [False], _LAYOUT)
    l1.finish_write([first])
    assert l1.reserve_read([]) == {}
    assert l1.unsafe_read([first, missing]) == {
        first: (L1Error.KEY_NOT_READABLE, None),
        missing: (L1Error.KEY_NOT_EXIST, None),
    }
    rows = l1.reserve_read([alias, missing, first])
    assert type(rows) is dict and type(rows[first]) is tuple
    assert list(rows) == [first, missing] and next(iter(rows)) is alias
    assert rows[missing] == (L1Error.KEY_NOT_EXIST, None)
    lease = rows[first][1]
    assert lease is not None
    ref = weakref.ref(lease)
    rows.clear()
    assert l1.finish_read([first])[first] is L1Error.SUCCESS
    other = l1.unsafe_read([first])[first][1]
    assert other is not None and other is not lease
    assert other.data_ptr == lease.data_ptr
    del lease
    assert ref() is None
    assert l1.finish_read([first])[first] is L1Error.SUCCESS
    l1.delete([first])
    assert l1.get_memory_usage()[0] == 4096
    del other
    assert l1.get_memory_usage()[0] == 0


def test_recycled_read_allocations_still_collect_view_cycles(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"recycle", "model", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    l1.reserve_read([key])
    for _ in range(3):
        lease = l1.unsafe_read([key])[key][1]
        assert lease is not None and gc.is_tracked(lease)
        ref = weakref.ref(lease)
        assert lease.is_valid()
        lease.invalidate()
        del lease
        assert ref() is None
    for _ in range(2):
        lease = l1.unsafe_read([key])[key][1]
        assert lease is not None and gc.is_tracked(lease)
        ref = weakref.ref(lease)
        lease.back_reference = lease
        del lease
        gc.collect()
        assert ref() is None
    l1.finish_read([key])
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 0


def test_read_leases_materialize_once_and_keep_independent_state(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    # First Party
    from lmcache.v1.distributed.l1_manager import rust_dram
    from lmcache.v1.memory_management import TensorMemoryObj

    key = ObjectKey(b"read", "model", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    created = 0
    original = rust_dram._RustLeasedMemoryObj

    def materialize(*args: object, **kwargs: object) -> TensorMemoryObj:
        nonlocal created
        created += 1
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rust_dram, "_RustLeasedMemoryObj", materialize)
    first = l1.reserve_read([key])[key][1]
    second = l1.unsafe_read([key])[key][1]
    assert isinstance(first, TensorMemoryObj) and isinstance(second, TensorMemoryObj)
    assert first is not second and first.data_ptr == second.data_ptr
    assert first.get_size() == second.shm_byte_length == 8
    assert created == 0
    assert first.pin() and first.is_pinned
    first.ref_count_up()
    first.invalidate()
    assert created == 1
    assert second.is_valid() and not second.is_pinned and second.get_ref_count() == 1
    assert created == 2
    assert first.unpin()
    first.ref_count_down()
    l1.finish_read([key])
    l1.delete([key])
    del first
    assert l1.get_memory_usage()[0] == 4096
    del second
    assert l1.get_memory_usage()[0] == 0


def test_native_reads_keep_regions_and_independent_fallbacks(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"packed-read", "model", 0)
    desc = MemoryLayoutDesc(list(_LAYOUT.shapes), list(_LAYOUT.dtypes))
    _, writer = l1.reserve_write([key], [False], desc)[key]
    assert writer is not None
    desc.shapes.clear()
    desc.dtypes.clear()
    assert writer.get_shape() == _LAYOUT.shapes[0]
    writer.set_used_size(4)
    l1.finish_write([key])
    del writer
    batch = l1.batch_from_keys([key])
    assert l1.lookup_native_prefix(batch, 0) == 1
    deadline = time.monotonic() + 10
    reads = l1.read_native_batch(batch, deadline)
    assert reads is not None
    region = reads.host_regions()[0]
    assert region is not None and region[1:] == (0, 4)
    assert not list(reads.materialized_objects())
    assert not reads._handles
    reordered = reads.with_positions(2, [1])
    assert reordered[0] is None and reordered[1] is reads[0]
    assert reads.handles[0] is reordered.handles[1]
    assert reads.host_regions()[0] == region
    l1.finish_native_read(batch, deadline)
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 4096
    del reads, reordered
    assert l1.get_memory_usage()[0] == 0


def test_batch_cache_releases_displaced_identities(l1: RustDramL1Manager) -> None:
    keys = [ObjectKey(chunk, "model", 0) for chunk in (b"a", b"b", b"c")]
    old = weakref.ref(keys[1].identity)
    batch = l1.batch_from_keys(keys)
    assert l1.batch_from_keys(keys.copy()) is batch
    keys.reverse()
    assert l1.batch_from_keys(keys)[0].chunk_hash == b"c"
    keys.clear()
    next_key = ObjectKey(b"d", "model", 0)
    last = weakref.ref(next_key.identity)
    l1.batch_from_keys([next_key])
    del next_key
    assert old() is None
    assert batch[1].chunk_hash == b"b"
    l1.close()
    assert last() is None


def test_batch_cache_reuses_live_requests_without_retaining_keys(
    l1: RustDramL1Manager,
) -> None:
    left = [ObjectKey(chunk, "model", 0) for chunk in (b"a", b"b")]
    right = [ObjectKey(b"c", "model", 0)]
    key = weakref.ref(left[0])
    tail = weakref.ref(left[1].identity)
    batch = l1.batch_from_keys(left)
    other = l1.batch_from_keys(right)
    assert l1.batch_from_keys(left.copy()) is batch
    del left
    assert key() is None and tail() is None
    assert l1.batch_from_keys(right) is other
    assert batch[1].chunk_hash == b"b"


@pytest.mark.parametrize("l1", [5], indirect=True)
def test_interleaved_tags_and_conflicting_publication(l1: RustDramL1Manager) -> None:
    a, b, c = (ObjectKey(chunk, "model", 0) for chunk in (b"a", b"b", b"c"))
    first = l1.reserve_write([a, b], [False, False], _LAYOUT, "first")
    second = l1.reserve_write([a, c], [False, False], _LAYOUT, "second")
    winner = first[a][1]
    loser = second[a][1]
    assert winner is not None and loser is not None
    assert loser.pin()
    assert l1.finish_write([b, b], "first") == {b: L1Error.SUCCESS}
    assert l1.finish_write([a], "first") == {a: L1Error.SUCCESS}
    assert l1.finish_write([a, c], "second") == dict.fromkeys([a, c], L1Error.SUCCESS)
    assert l1.get_quarantined_memory_usage() == 8
    read = l1.reserve_read([a])[a][1]
    assert read is not None and read.data_ptr == winner.data_ptr
    assert loser.unpin()
    assert l1.finish_read([a]) == {a: L1Error.SUCCESS}
    assert not l1._staging


def test_writer_leases_defer_views_and_keep_cycles_collectible(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    # First Party
    from lmcache.v1.distributed.l1_manager import rust_dram

    key = ObjectKey(b"writer", "model", 0)
    original = rust_dram._RustLeasedMemoryObj
    views = []

    def new_view(*args):
        views.append(1)
        return original(*args)

    monkeypatch.setattr(rust_dram, "_RustLeasedMemoryObj", new_view)
    l1.register_listener(L1EvictionPolicy(LRUEvictionPolicy()))
    writer = l1.reserve_write([key], [False], _LAYOUT)[key][1]
    assert writer is not None and writer.get_size() == 8
    assert not writer.is_temporary and not writer.is_pinned
    assert l1.finish_write([key])[key] == L1Error.SUCCESS
    assert not views
    vars(writer)["extra"] = writer
    assert len(views) == 1
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 4096
    ref = weakref.ref(writer)
    del writer
    gc.collect()
    assert ref() is None and l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_hot_reads_revalidate_order_and_never_own_requests(
    l1: RustDramL1Manager,
) -> None:
    keys = [ObjectKey(h, "model", 0) for h in (b"one", b"two")]
    l1.reserve_write(keys, [False] * 2, _LAYOUT)
    l1.finish_write(keys)
    for _ in range(3):
        l1.reserve_read(keys)
        l1.finish_read(keys)
    old = weakref.ref(keys[1])
    keys[1] = ObjectKey(b"missing", "model", 0)
    assert old() is None
    assert l1.reserve_read(keys)[keys[1]] == (L1Error.KEY_NOT_EXIST, None)
    l1.finish_read(keys)
    anchor = weakref.ref(keys[0])
    del keys
    assert anchor() is None


@pytest.mark.parametrize("l1", [3], indirect=True)
def test_publication_listener_gets_current_keys_and_skips_temporary(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    listener = L1EvictionPolicy(LRUEvictionPolicy())
    seen: list[ObjectKey] = []
    monkeypatch.setattr(listener, "on_l1_keys_write_finished", seen.extend)
    l1.register_listener(listener)
    keys = [ObjectKey(bytes([n]), "model", 0) for n in range(3)]
    assert len(l1.reserve_write(keys, [False, True, False], _LAYOUT, "a")) == 3
    current = [
        ObjectKey(identity=k.identity, extra_attributes={"new": True})
        for k in reversed(keys)
    ]
    results = l1.finish_write([*current, current[0]], "a")
    assert list(results) == current and all(
        v == L1Error.SUCCESS for v in results.values()
    )
    assert all(a is b for a, b in zip(results, current, strict=True))
    assert len(seen) == 2 and seen[0] is current[0] and seen[1] is current[2]
    assert not l1._staging


def test_unowned_public_commit_distinguishes_transfer_writer(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"transfer", "model", 0)
    assert l1.finish_write([key, key]) == {key: L1Error.KEY_NOT_EXIST}
    batch = l1.batch_from_keys([key])
    writers = l1.reserve_write_batch(batch, _LAYOUT, "store")
    assert l1.finish_write([key], "store") == {key: L1Error.KEY_IN_WRONG_STATE}
    assert l1.finish_write([key]) == {key: L1Error.KEY_NOT_EXIST}
    l1.finish_write_batch(batch, writers, "store", False, None)
    assert l1.finish_write([key], "store") == {key: L1Error.KEY_NOT_EXIST}


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_rejected_writers_do_not_consume_prior_grants(l1: RustDramL1Manager) -> None:
    a, b = [ObjectKey(k, "m", 0) for k in (b"a", b"b")]
    first = l1.reserve_write([a, b], [False, True], _LAYOUT)
    assert all(obj is not None for _, obj in first.values())
    busy = l1.reserve_write([b, a, b], [False] * 3, _LAYOUT)
    assert list(busy) == [b, a]
    assert all(value == (L1Error.KEY_NOT_WRITABLE, None) for value in busy.values())
    assert l1.finish_write([a, b]) == dict.fromkeys([a, b], L1Error.SUCCESS)


@pytest.mark.parametrize("l1", [4], indirect=True)
def test_resident_rejection_allows_explicit_and_partial_writes(
    l1: RustDramL1Manager,
) -> None:
    a, b, c = [ObjectKey(k, "m", 0) for k in (b"a", b"b", b"c")]
    l1.reserve_write([a, b], [False] * 2, _LAYOUT)
    assert l1.finish_write([a, b]) == dict.fromkeys([a, b], L1Error.SUCCESS)
    blocked = l1.reserve_write([b, a], [False] * 2, _LAYOUT)
    assert list(blocked.values()) == [(L1Error.KEY_NOT_WRITABLE, None)] * 2
    mixed = l1.reserve_write([b, c], [False] * 2, _LAYOUT)
    assert mixed[b] == (L1Error.KEY_NOT_WRITABLE, None)
    assert mixed[c][0] is L1Error.SUCCESS
    retry = l1.reserve_write([a], [False], _LAYOUT, allow_resident=True)
    assert retry[a][0] is L1Error.SUCCESS
    assert l1.finish_write([a, c]) == dict.fromkeys([a, c], L1Error.SUCCESS)


def test_policy_keys_preserve_tags_and_private_snapshots(l1: RustDramL1Manager) -> None:
    # First Party
    from lmcache.v1.distributed.l1_manager.rust_dram import _policy_key

    empty = ObjectKey(b"a", "m", 3, 7, "tenant")
    tagged = ObjectKey(b"a", "m", 3, 7, "tenant", tags={"zone": "us"})
    batch = l1.batch_from_keys([empty, tagged])
    assert not batch[0].has_tags and batch[1].has_tags
    assert _policy_key(batch[0]) == empty
    assert (
        _policy_key(batch[0]).identity.tags is not _policy_key(batch[0]).identity.tags
    )
    assert _policy_key(batch[1]) == tagged
    assert _policy_key(tagged.identity) == tagged


def test_batch_with_digest_subclass_does_not_retain_tail_identity(
    l1: RustDramL1Manager,
) -> None:
    class Digest(bytes):
        pass

    anchor = ObjectKey(b"first", "model", 0)
    tail = ObjectKey(Digest(b"second"), "model", 0)
    identity = weakref.ref(tail.identity)
    batch = l1.batch_from_keys([anchor, tail])
    del tail
    assert identity() is None
    assert batch[0].chunk_hash == anchor.chunk_hash
    assert batch[1].chunk_hash == b"second"


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_ordered_views_require_every_lock_and_preserve_duplicates(
    l1: RustDramL1Manager,
) -> None:
    a, b = keys = [ObjectKey(h, "model", 0) for h in (b"a", b"b")]
    writers = l1.reserve_write(keys, [False, False], _LAYOUT)
    l1.finish_write(keys)
    assert l1.read_locked_views([]) == []
    assert l1.reserve_prefetch_hits([a], 1) == [0]
    assert l1.read_locked_views(keys) is None
    assert l1.reserve_prefetch_hits([b], 1) == [0]
    views = l1.read_locked_views([b, a, b])
    assert views is not None
    left, middle, right = views
    assert left is not right and left.data_ptr == right.data_ptr
    assert middle.data_ptr != left.data_ptr
    assert left.pin() and not right.is_pinned and left.unpin()
    assert l1.finish_read(keys) == dict.fromkeys(keys, L1Error.SUCCESS)
    assert l1.read_locked_views(keys) is None
    del writers, views, left, middle
    l1.delete(keys)
    assert l1.get_memory_usage()[0] == 4096
    del right
    assert l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("l1", [3], indirect=True)
def test_release_rechecks_order_aliases_and_mixed_status(
    l1: RustDramL1Manager,
) -> None:
    """A partial or changed request must release only the supplied identities."""
    a, b, c = keys = [ObjectKey(k, "m", 0) for k in (b"a", b"b", b"c")]
    l1.reserve_write(keys, [False] * 3, _LAYOUT)
    l1.finish_write(keys)
    l1.reserve_read(keys)
    alias = ObjectKey(identity=b.identity, extra_attributes={"changed": True})
    released = l1.finish_read([a, alias, c])
    assert list(released)[1] is alias
    assert list(released.values()) == [L1Error.SUCCESS] * 3
    l1.reserve_read(keys)
    missing = ObjectKey(b"absent", "m", 0)
    assert l1.finish_read([a, c, missing]) == {
        a: L1Error.SUCCESS,
        c: L1Error.SUCCESS,
        missing: L1Error.KEY_NOT_EXIST,
    }
    assert l1.read_locked_views([b]) is not None
    assert l1.finish_read([b]) == {b: L1Error.SUCCESS}
    assert all(l1.is_key_evictable(k) for k in keys)


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_partial_writer_abort_releases_snapshot_before_retry(
    l1: RustDramL1Manager,
) -> None:
    """An aborted position must return to a full pool before its peers finish."""
    a, b = keys = [ObjectKey(k, "m", 0) for k in (b"a", b"b")]
    l1.reserve_write(keys, [False, False], _LAYOUT, "tag")
    keys.reverse()
    assert l1.finish_write_and_delete([a], "tag") == {a: L1Error.SUCCESS}
    assert l1.get_memory_usage()[0] == 4096
    replacement = l1.reserve_write([a], [False], _LAYOUT, "tag")[a][1]
    assert replacement is not None
    assert l1.finish_write(keys, "tag") == dict.fromkeys(keys, L1Error.SUCCESS)
    read = l1.reserve_read(keys)
    current = read[a][1]
    assert current is not None and current.data_ptr == replacement.data_ptr
    assert l1.finish_read(keys) == dict.fromkeys(keys, L1Error.SUCCESS)


def test_unobserved_rows_drop_weakrefs_before_allocation_reuse(
    l1: RustDramL1Manager,
) -> None:
    """A saved tuple keeps only its own lease, even after close."""
    key = ObjectKey(b"row", "m", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    saved = l1.reserve_read([key])[key]
    called: list[object] = []
    for _ in range(20):
        lease = l1.unsafe_read([key])[key][1]
        assert lease is not None and lease is not saved[1]
        ref = weakref.ref(lease, called.append)
        del lease
        assert ref() is None and called[-1] is ref
    assert len(called) == 20
    assert l1.finish_read([key]) == {key: L1Error.SUCCESS}
    l1.close()
    assert saved[1] is not None and saved[1].get_size() == 8
    del saved
    assert l1.get_memory_usage()[0] == 0


def test_ordered_storage_exception_releases_locks_but_keeps_escaped_view() -> None:
    """An aborted prefetch consumer must not revoke its exported storage."""
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    settings = _settings(implementation="rust", size_gb=16384 / (1 << 30))
    config = parse_args_to_config(
        get_arg_parser().parse_args(
            ["--eviction-policy", "noop", "--l1-manager", json.dumps(settings)]
        )
    )
    storage = StorageManager(config)
    try:
        (manager,) = storage.l1_managers()
        assert isinstance(manager, RustDramL1Manager)
        keys = [ObjectKey(k, "m", 0) for k in (b"a", b"b")]
        reservations = storage.reserve_write(keys, _LAYOUT)
        owners = l1_owners_of(reservations)
        for i, key in enumerate(keys):
            tensor = reservations[key].raw_tensor
            assert tensor is not None
            tensor.fill_(i + 1)
        storage.finish_write(keys, owners)
        del tensor, reservations
        assert manager.reserve_prefetch_hits(keys, 1) == [0, 1]
        with pytest.raises(RuntimeError, match="consumer failed"):
            with storage.read_prefetched_results(keys[::-1], owners) as views:
                assert views is not None
                escaped = views[0]
                assert bytes(escaped.byte_array) == bytes([2]) * 8
                raise RuntimeError("consumer failed")
        assert manager.read_locked_views(keys) is None
        assert all(manager.is_key_evictable(key) for key in keys)
        manager.delete(keys)
        del views
        assert bytes(escaped.byte_array) == bytes([2]) * 8
    finally:
        storage.close()


@pytest.mark.parametrize("l1", [520], indirect=True)
def test_cold_read_hashes_stop_at_a_hole_or_changed_identity(
    l1: RustDramL1Manager,
) -> None:
    """Keep current keys on both sides of the bounded cold hash cache."""
    keys = [ObjectKey(i.to_bytes(4, "big"), "m", 0) for i in range(520)]
    l1.reserve_write(keys, [False] * len(keys), _LAYOUT)
    l1.finish_write(keys)
    l1.reserve_read(keys)
    rebuilt = [
        ObjectKey(identity=k.identity, extra_attributes={"i": i})
        for i, k in enumerate(keys)
    ]
    read = l1.unsafe_read(rebuilt)
    assert all(a is b for a, b in zip(read, rebuilt, strict=True))
    assert all(read[k][0] == L1Error.SUCCESS for k in keys)
    assert l1.finish_read(rebuilt) == dict.fromkeys(keys, L1Error.SUCCESS)

    missing = ObjectKey(b"gone", "m", 0)
    mixed = [keys[0], missing, *keys[2:]]
    l1.reserve_read(mixed)
    mixed[2], mixed[3] = mixed[3], mixed[2]
    results = l1.unsafe_read(mixed)
    assert results[missing] == (L1Error.KEY_NOT_EXIST, None)
    assert results[keys[2]][0] == L1Error.SUCCESS
    assert l1.finish_read(mixed)[missing] == L1Error.KEY_NOT_EXIST
    assert all(l1.is_key_evictable(k) for k in keys)


def test_inline_tensor_preserves_layout_and_escaped_storage(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"inline", "model", 0)
    layout = MemoryLayoutDesc([torch.Size([2, 3])], [torch.float32])
    _, writer = l1.reserve_write([key], [False], layout)[key]
    assert writer is not None
    original = writer.tensor
    assert original is not None and original.shape == (2, 3)
    original.fill_(17)
    original.transpose_(0, 1)
    assert writer.tensor is not None and writer.tensor.shape == (2, 3)
    del original, writer
    assert l1.finish_write([key])[key] == L1Error.SUCCESS
    assert l1.reserve_prefetch_hits([key], 1) == [0]
    views = l1.read_locked_views([key])
    assert views is not None
    escaped = views[0].tensor
    assert escaped is not None and escaped.dtype == torch.float32
    assert escaped.data_ptr() == views[0].data_ptr
    assert escaped.shape == (2, 3)
    assert escaped.untyped_storage().nbytes() == 4096
    other = views[0].tensor
    assert other is not None and other is not escaped
    assert other.data_ptr() == escaped.data_ptr()
    other.transpose_(0, 1)
    assert escaped.shape == (2, 3)
    del other
    assert views[0].get_shape() == (2, 3)
    del views
    l1.finish_read([key])
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 4096
    assert torch.equal(escaped, torch.full((2, 3), 17.0))
    del escaped
    assert l1.get_memory_usage()[0] == 0


def test_inline_narrowed_read_uses_byte_view(l1: RustDramL1Manager) -> None:
    key = ObjectKey(b"narrow", "model", 0)
    layout = MemoryLayoutDesc([torch.Size([4])], [torch.float32])
    _, writer = l1.reserve_write([key], [False], layout)[key]
    assert writer is not None
    writer.set_used_size(3)
    writer.byte_array.cast("B")[:] = b"abc"
    assert l1.finish_write([key])[key] == L1Error.SUCCESS
    assert l1.reserve_prefetch_hits([key], 1) == [0]
    views = l1.read_locked_views([key])
    assert views is not None
    tensor = views[0].tensor
    assert tensor is not None and tensor.dtype == torch.uint8
    assert tensor.tolist() == [97, 98, 99]
    assert l1.finish_read([key])[key] == L1Error.SUCCESS


@pytest.mark.parametrize("l1", [3], indirect=True)
def test_interleaved_writers_keep_other_grants_on_the_same_tag(
    l1: RustDramL1Manager,
) -> None:
    a, b, c = (ObjectKey(name, "model", 0) for name in (b"a", b"b", b"c"))
    first = l1.reserve_write([a, b], [False, False], _LAYOUT, tag="tag")
    second = l1.reserve_write([c], [False], _LAYOUT, tag="tag")
    writer = second[c][1]
    assert first[a][1] is not None and first[b][1] is not None
    assert writer is not None
    alias = ObjectKey(b"a", "model", 0, extra_attributes={"alias": True})
    result = l1.finish_write([b, alias, a], tag="tag")
    assert list(result) == [b, a] and list(result)[1] is alias
    assert list(result.values()) == [L1Error.SUCCESS, L1Error.SUCCESS]
    assert l1.get_staging_memory_usage() == 8
    assert l1.finish_write([c], tag="tag") == {c: L1Error.SUCCESS}
    assert l1.get_staging_memory_usage() == 0
    _, saved = l1.reserve_read([c])[c]
    assert saved is not None and saved.data_ptr == writer.data_ptr
    l1.finish_read([c])


@pytest.mark.parametrize("l1", [4], indirect=True)
def test_concurrent_batches_retire_only_their_own_snapshot(
    l1: RustDramL1Manager,
) -> None:
    a, b, c, d = [ObjectKey(bytes([n]), "m", 0) for n in range(4)]
    for keys in ([a, b], [c, d]):
        l1.reserve_write(keys, [False, False], _LAYOUT)
    assert len(l1._pending) == 2
    assert l1.finish_write([c, d]) == dict.fromkeys([c, d], L1Error.SUCCESS)
    assert list(l1._pending) == [id(a)]
    assert l1.finish_write_and_delete([b]) == {b: L1Error.SUCCESS}
    assert not l1._pending
    assert l1.finish_write([a]) == {a: L1Error.SUCCESS}
    assert l1.get_staging_memory_usage() == 0
    assert l1.get_memory_usage()[0] == 3 * 4096


def test_read_listener_can_reenter_and_raise(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = ObjectKey(b"nested", "model", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    for _ in range(3):
        l1.reserve_read([key])
        l1.finish_read([key])
    assert l1._read_turns.hot
    listener = L1EvictionPolicy(LRUEvictionPolicy())

    def nested(keys: list[ObjectKey]) -> None:
        assert l1.unsafe_read(keys)[key][0] == L1Error.SUCCESS
        raise ValueError("listener failed")

    monkeypatch.setattr(listener, "on_l1_keys_reserved_read", nested)
    l1.register_listener(listener)
    with pytest.raises(ValueError, match="listener failed"):
        l1.reserve_read([key])
    l1.unregister_listener(listener)
    assert l1._read_turns.owner is None
    assert l1.finish_read([key]) == {key: L1Error.SUCCESS}


def test_writer_reentry_does_not_wait_for_blocked_reader(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    if l1._owns_lock():
        pytest.skip("No lock ownership probe")
    l1._read_turns.hot = True
    key = ObjectKey(b"pending", "model", 0)
    listener = L1EvictionPolicy(LRUEvictionPolicy())
    admitted = Event()
    turns = type(l1._read_turns)
    enter = turns.__enter__

    def signal(turn) -> None:
        enter(turn)
        admitted.set()

    monkeypatch.setattr(turns, "__enter__", signal)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with l1._lock:
            reader = pool.submit(l1.reserve_read, [key])
            assert admitted.wait(timeout=5)

            # The admitted reader is waiting for the writer's RLock.
            # Fail immediately if the callback tries to join its queue.
            def unexpected(turn) -> None:
                pytest.fail("nested read queued behind its own manager lock")

            monkeypatch.setattr(turns, "__enter__", unexpected)
            monkeypatch.setattr(listener, "on_l1_keys_write_finished", l1.touch_keys)
            l1.register_listener(listener)
            l1.reserve_write([key], [False], _LAYOUT)
            assert l1.finish_write([key]) == {key: L1Error.SUCCESS}
            l1.unregister_listener(listener)
        assert reader.result(timeout=5)[key][0] == L1Error.SUCCESS
    monkeypatch.setattr(turns, "__enter__", enter)
    assert l1.finish_read([key]) == {key: L1Error.SUCCESS}


def test_interrupted_read_leaves_no_waiter(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = l1._read_turns

    def interrupt(condition) -> None:
        raise InterruptedError

    with turns:
        with monkeypatch.context() as patch:
            patch.setattr(Condition, "wait", interrupt)
            with pytest.raises(InterruptedError):
                with turns:
                    pytest.fail("admitted a second reader")
        assert not turns._waiting
