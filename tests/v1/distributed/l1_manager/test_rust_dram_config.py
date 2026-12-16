# SPDX-License-Identifier: Apache-2.0
"""Exercise the production L1 selection and storage path with either backend."""

# Standard
import json
import sys
import time

# Third Party
import pytest
import torch

# First Party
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
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l1_manager.factory import create_l1_manager
from lmcache.v1.distributed.l1_manager.rust_dram import RustDramL1Manager
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext

_LAYOUT = MemoryLayoutDesc([torch.Size([8])], [torch.uint8])


def _settings(**options: object) -> dict[str, object]:
    return {
        "type": "DRAM",
        "tag": "test",
        "size_gb": 4096 / (1 << 30),
        "use_lazy": False,
        **options,
    }


@pytest.mark.parametrize("implementation", [None, "rust"], ids=["default", "rust"])
def test_config_selects_l1_used_by_storage_manager(implementation: str | None) -> None:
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
    context = MPCacheServerContext(config)
    storage = context.storage_manager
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
        context.close()


def test_dram_backend_is_per_pool() -> None:
    python_pool = _settings(tag="first", init_size_gb=4096 / (1 << 30), size_gb=0.1)
    rust_pool = _settings(tag="second", implementation="rust")
    for pool in (python_pool, rust_pool):
        del pool["use_lazy"]
    parser = get_arg_parser()
    config = parse_args_to_config(
        parser.parse_args(
            [
                "--eviction-policy",
                "LRU",
                "--l1-manager",
                json.dumps(python_pool),
                "--l1-manager",
                json.dumps(rust_pool),
            ]
        )
    )
    first, second = config.l1_manager_configs
    assert isinstance(first, DRAML1ManagerConfig) and first.implementation == "python"
    assert isinstance(second, DRAML1ManagerConfig) and second.implementation == "rust"
    assert not second.memory_config.use_lazy
    with pytest.raises(ValueError, match="DRAM implementation"):
        DRAML1ManagerConfig.from_dict(
            _settings(implementation="unknown"), EvictionConfig("LRU")
        )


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
        reads = l1.reserve_read(keys)
        assert reads[keys[0]][0] == L1Error.SUCCESS
        assert reads[keys[1]] == (L1Error.KEY_NOT_EXIST, None)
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
        assert status.get("implementation", "python") == storage_implementation
        assert (
            status["store_controller"].get("implementation", "python") == implementation
        )
        assert (
            status["prefetch_controller"].get("implementation", "python")
            == implementation
        )
        loop = "rust" if implementation == "rust" else "python"
        assert status["store_controller"].get("loop_implementation", "python") == loop
        assert (
            status["prefetch_controller"].get("loop_implementation", "python") == loop
        )
        storage.finish_read_prefetched([key], l1_owners=result.l1_owners)
    finally:
        storage.close()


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
