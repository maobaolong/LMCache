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
def test_config_selects_l1_used_by_storage_manager(implementation: str | None) -> None:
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
    finally:
        storage.close()


def test_rust_retained_views_prevent_reuse_and_survive_pool_close() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    l1 = create_l1_manager(
        DRAML1ManagerConfig.from_dict(
            _settings(implementation="rust"), EvictionConfig("noop")
        )
    )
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
