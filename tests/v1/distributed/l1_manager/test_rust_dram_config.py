# SPDX-License-Identifier: Apache-2.0
"""Exercise the production L1 selection and storage path with either backend."""

# Standard
import json
import sys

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
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l1_manager.factory import create_l1_manager
from lmcache.v1.distributed.l1_manager.rust_dram import RustDramL1Manager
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
