# SPDX-License-Identifier: Apache-2.0
"""Exercise the production L1 selection and storage path with either backend."""

# Standard
from unittest.mock import Mock
import gc
import json
import sys
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    L1BackendType,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    DRAML1ManagerConfig,
    EvictionConfig,
    RustDRAML1ManagerConfig,
    get_arg_parser,
    l1_medium_name,
    parse_args,
    parse_args_to_config,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface, L1ManagerListener
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l1_manager.factory import create_l1_manager
from lmcache.v1.distributed.storage_manager import l1_owners_of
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


@pytest.mark.parametrize("pool_type", ["DRAM", "DRAM-RUST"])
def test_config_selects_l1_used_by_storage_manager(
    pool_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if pool_type == "DRAM-RUST":
        native = pytest.importorskip("lmcache.v1.distributed._rust_core")

        def forbidden(*args: object, **kwargs: object) -> None:
            pytest.fail("Rust pools must never construct the Python DRAM manager")

        monkeypatch.setattr(DramL1Manager, "__init__", forbidden)
    parser = get_arg_parser()
    settings = _settings(type=pool_type, size_gb=16384 / (1 << 30))
    config = parse_args_to_config(
        parser.parse_args(
            ["--eviction-policy", "noop", "--l1-manager", json.dumps(settings)]
        )
    )
    context = MPCacheServerContext(config)
    storage = context.storage_manager
    try:
        (l1,) = storage.l1_managers()
        assert isinstance(l1, L1ManagerInterface)
        assert l1.get_capacity_bytes() == 16384
        assert l1.backend_type is L1BackendType.DRAM
        assert l1.get_memory_tags() == MemoryTags(
            MemorySegment.DRAM, MemoryResidency.LOCAL
        )
        if pool_type == "DRAM-RUST":
            assert type(l1) is native.RustDramL1Manager
            status = l1.report_status()
            assert status["rust_core_loaded"] is True
            assert status["implementation"] == "rust"
        else:
            assert type(l1) is DramL1Manager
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
    rust_pool = _settings(tag="second", type="DRAM-RUST")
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
    assert type(first) is DRAML1ManagerConfig
    assert type(second) is RustDRAML1ManagerConfig
    assert l1_medium_name(first) == l1_medium_name(second) == "dram"
    assert not second.memory_config.use_lazy


def test_mixed_pools_share_the_dram_capacity_bucket() -> None:
    native = pytest.importorskip("lmcache.v1.distributed._rust_core")
    config = parse_args(
        [
            "--eviction-policy",
            "noop",
            "--l1-manager",
            json.dumps(_settings(tag="_default")),
            "--l1-manager",
            json.dumps(_settings(type="DRAM-RUST", tag="rust")),
        ]
    )
    context = MPCacheServerContext(config)
    try:
        storage = context.storage_manager
        first, second = storage.l1_managers()
        assert type(first) is DramL1Manager
        assert type(second) is native.RustDramL1Manager
        assert first.get_memory_tags() == second.get_memory_tags()
        assert storage.report_status()["l1_capacity_bytes_by_backend"] == {"dram": 8192}
    finally:
        context.close()


@pytest.mark.parametrize("pool_type", ["DRAM", "DRAM-RUST"])
def test_no_implementation_selector(pool_type: str) -> None:
    spec = _settings(type=pool_type, implementation="rust")
    with pytest.raises(ValueError, match="Unknown L1 fields.*implementation"):
        parse_args(["--eviction-policy", "noop", "--l1-manager", json.dumps(spec)])


def test_rust_pool_rejects_reserved_tag_and_spdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = ["--eviction-policy", "LRU", "--l1-manager"]
    with pytest.raises(ValueError, match="_default"):
        parse_args([*args, json.dumps(_settings(type="DRAM-RUST", tag="_default"))])
    monkeypatch.setattr(
        "lmcache.v1.distributed.config._spdk_requires_hugepages", lambda _: 1
    )
    with pytest.raises(ValueError, match="SPDK"):
        parse_args([*args, json.dumps(_settings(type="DRAM-RUST"))])


def test_closed_rust_manager_releases_listener_cycle() -> None:
    """A controller may retain the manager that registered it as a listener."""
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    config = RustDRAML1ManagerConfig.from_dict(
        _settings(type="DRAM-RUST"), EvictionConfig("noop")
    )
    manager = create_l1_manager(config)
    ref = weakref.ref(manager)
    manager.register_listener(Mock(spec=L1ManagerListener, manager=manager))
    manager.close()
    del manager
    gc.collect()
    assert ref() is None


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
    rust = RustDRAML1ManagerConfig.from_dict(_settings(type="DRAM-RUST"), eviction)
    with pytest.raises(RuntimeError, match="LMCACHE_BUILD_RUST_CORE=1"):
        create_l1_manager(rust)


@pytest.mark.parametrize(
    "options",
    [
        {"use_lazy": True},
        {"shm_name": "pool"},
        {"mlock": True},
        {"use_hugepages": True},
    ],
)
def test_rust_dram_rejects_unsupported_pool_options(options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="fixed private pool|Unknown L1 fields"):
        RustDRAML1ManagerConfig.from_dict(
            _settings(type="DRAM-RUST", **options), EvictionConfig("noop")
        )
