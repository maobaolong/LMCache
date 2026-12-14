# SPDX-License-Identifier: Apache-2.0

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import cast
from unittest.mock import Mock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerListener
from lmcache.v1.distributed.l1_manager._rust_arena import Arena, Slice
from lmcache.v1.distributed.l1_manager.prototype_rust import (
    PrototypeRustL1Manager,
    _Index,
)
from lmcache.v1.distributed.memory_manager import L1MemoryManager


@pytest.fixture
def manager() -> Iterator[PrototypeRustL1Manager]:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    manager = PrototypeRustL1Manager(
        L1MemoryManagerConfig(
            size_in_bytes=128, align_bytes=64, use_lazy=False, shm_name=""
        ),
        hash_len=1,
    )
    try:
        yield manager
    finally:
        manager.close()


def test_write_read_and_native_eviction(manager: PrototypeRustL1Manager) -> None:
    key = ObjectKey(b"a", "test-model", 0)
    other = ObjectKey(b"b", "test-model", 0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([16])], dtypes=[torch.float32])
    results = manager.reserve_write([key, other], [False, False], layout)
    for i, key_to_write in enumerate((key, other), start=1):
        error, obj = results[key_to_write]
        assert error is L1Error.SUCCESS and obj is not None
        assert obj.get_l1_manager() == manager.l1_manager_id
        raw = obj.raw_tensor
        assert raw is not None
        raw.fill_(i)
    assert manager.unsafe_read([key])[key][0] is L1Error.KEY_NOT_EXIST
    assert manager.finish_write([key, other]) == dict.fromkeys(
        (key, other), L1Error.SUCCESS
    )
    error, read_obj = manager.reserve_read([key])[key]
    assert error is L1Error.SUCCESS and read_obj is not None
    raw = read_obj.raw_tensor
    assert raw is not None
    assert raw.tolist() == [1] * 64
    del results, obj
    assert manager.evict(2) == [other]
    assert manager.get_memory_usage()[0] == 64
    assert manager.finish_read([key]) == {key: L1Error.SUCCESS}
    assert manager.evict(2) == [key]
    assert manager.get_memory_usage()[0] == 64
    del read_obj, raw
    assert manager.get_memory_usage()[0] == 0
    assert manager.memcheck()


def test_rejected_writes_and_reset_preserve_pool(
    manager: PrototypeRustL1Manager,
) -> None:
    key = ObjectKey(b"a", "test-model", 0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([16])], dtypes=[torch.float32])
    assert manager.reserve_write([key], [False], layout)[key][0] is L1Error.SUCCESS
    assert (
        manager.reserve_write([key], [False], layout)[key][0]
        is L1Error.KEY_NOT_WRITABLE
    )
    assert manager.get_staging_memory_usage() == 64
    assert manager.finish_write_and_delete([key]) == {key: L1Error.SUCCESS}
    assert manager.evict(1) == []
    manager.clear(force=True)
    assert manager.get_memory_usage()[0] == 0
    assert manager.report_status()["total_object_count"] == 0
    assert manager.reserve_write([key], [False], layout)[key][0] is L1Error.SUCCESS


def test_views_pins_and_recycling(manager: PrototypeRustL1Manager) -> None:
    """Check actual tensor reads, deferred retirement and stale views."""
    a, b, c = [ObjectKey(k, "model", 0) for k in (b"a", b"b", b"c")]
    layout = MemoryLayoutDesc(
        [torch.Size([4]), torch.Size([8])], [torch.float32, torch.uint8]
    )
    reserved = manager.reserve_write([a, b], [False, False], layout)
    obj = reserved[a][1]
    assert obj is not None and obj.get_size() == 24
    assert obj.get_physical_size() == 64 and obj.shm_offset == 0
    desc = manager.get_l1_memory_desc()
    assert desc is not None and obj.data_ptr == desc.ptr
    neighbor = reserved[b][1]
    assert neighbor is not None and neighbor.shm_offset == 64
    assert neighbor.data_ptr == desc.ptr + 64
    if isinstance(neighbor, Slice):
        assert neighbor._metadata is None and neighbor._raw is None
    first, second = obj.get_tensor(0), obj.get_tensor(1)
    assert first is not None and first.fill_(5).tolist() == [5.0] * 4
    assert second is not None and second.fill_(9).tolist() == [9] * 8
    obj.set_used_size(21)
    assert obj.shm_byte_length == len(obj.byte_array) == 21
    # Staging accounts allocated layout bytes, irrespective of used_size.
    assert manager.get_staging_memory_usage() == 48
    assert manager.finish_write([a, b])[a] is L1Error.SUCCESS
    reader = manager.reserve_read([a], 2)[a][1]
    assert reader is not None and reader is not obj and reader.get_size() == 21
    del reserved, neighbor, reader
    assert manager.finish_read([a])[a] is L1Error.SUCCESS
    assert manager.evict(1) == [b]
    assert manager.evict(1) == []
    obj.pin()
    assert manager.finish_read([a])[a] is L1Error.SUCCESS
    assert manager.evict(1) == [a]
    assert obj.is_valid() and manager.get_memory_usage()[0] == 64
    manager.clear(force=True)
    obj.unpin()
    assert manager.reserve_write([c], [False], layout)[c][0] is L1Error.SUCCESS
    assert obj.is_valid() and manager.get_memory_usage()[0] == 128
    del obj
    assert first.tolist() == [5.0] * 4 and second.tolist() == [9] * 8
    del first, second
    assert manager.get_memory_usage()[0] == 64
    assert manager.memcheck()


def test_mixed_groups_and_input_mutation(manager: PrototypeRustL1Manager) -> None:
    """Prefix, rank, duplicate identities and in-place list changes stay distinct."""
    layout = MemoryLayoutDesc([torch.Size([64])], [torch.uint8])
    a = ObjectKey(b"a", "m", 0)
    b = ObjectKey(b"a", "m", 1)
    c = ObjectKey(b"a", "m", 0, cache_salt="s")
    req = [a, a]
    assert list(manager.reserve_write(req, [False] * 2, layout)) == [a]
    req[0] = b
    req.pop()
    assert manager.finish_write(req) == {b: L1Error.KEY_NOT_EXIST}
    assert manager.finish_write([a]) == {a: L1Error.SUCCESS}
    assert all(
        code is L1Error.OUT_OF_MEMORY
        for code, _ in manager.reserve_write([b, c], [False] * 2, layout).values()
    )
    interleaved = [a, b, ObjectKey(b"b", "m", 0)]
    oom = manager.reserve_write(interleaved, [False] * 3, layout)
    assert list(oom) == interleaved
    # #43 rejects residents before checking the space needed for new rows.
    assert oom[a][0] is L1Error.KEY_NOT_WRITABLE
    assert all(v[0] is L1Error.OUT_OF_MEMORY for k, v in oom.items() if k != a)
    assert manager.get_staging_memory_usage() == 0
    assert manager.evict(1) == [a]
    assert manager.reserve_write([b, c], [False] * 2, layout)[b][0] is L1Error.SUCCESS
    assert manager.finish_write([c, b]) == dict.fromkeys([b, c], L1Error.SUCCESS)
    assert manager.reserve_read([a])[a][0] is L1Error.KEY_NOT_EXIST
    assert manager.reserve_read([c, c])[c][0] is L1Error.SUCCESS
    assert manager.finish_read([c])[c] is L1Error.SUCCESS
    assert manager.finish_read([c])[c] is L1Error.SUCCESS
    assert manager.evict(2) == [b, c]


def test_cached_batches_and_reuse(manager: PrototypeRustL1Manager) -> None:
    """A copied result, a replaced key and a reused offset are independent."""
    key = ObjectKey(b"a", "m", 0)
    alt = ObjectKey(b"a", "m", 0, extra_attributes={"request": 2})
    keys = [key]
    layout = MemoryLayoutDesc([torch.Size([128])], [torch.uint8])
    first = manager.reserve_write(keys, [False], layout)[key][1]
    assert first is not None
    manager.finish_write(keys).clear()
    manager.reserve_read(keys).clear()
    view = manager.unsafe_read(keys)[key][1]
    assert view is not None and view is not first and view.data_ptr == first.data_ptr
    manager.finish_read(keys).clear()
    assert manager.unsafe_read(keys)[key][0] is L1Error.KEY_NOT_READABLE
    assert manager.evict(1) == keys
    assert first.is_valid()
    assert manager.reserve_write(keys, [False], layout)[key][0] is L1Error.OUT_OF_MEMORY
    del first, view
    second = manager.reserve_write(keys, [False], layout)[key][1]
    assert second is not None
    manager.finish_write(keys)
    new_view = manager.reserve_read(keys)[key][1]
    assert new_view is not None and new_view.data_ptr == second.data_ptr
    keys[0] = alt
    assert next(iter(manager.unsafe_read(keys))) is alt
    assert manager.finish_read(keys) == {alt: L1Error.SUCCESS}
    assert manager.memcheck()


def test_packed_grants_and_real_storage() -> None:
    """Check offsets, grant lifetimes, contents, rollback and coalescing."""
    if not hasattr(pytest.importorskip("lmcache_l1_index_rs"), "_Arena"):
        pytest.skip("Requires the arena extension")
    pool = L1MemoryManager(
        L1MemoryManagerConfig(
            size_in_bytes=128, align_bytes=64, use_lazy=False, shm_name=""
        )
    )
    arena = Arena(pool, 1, 128, 64)
    native = arena.native
    index = cast(_Index, native.index)
    try:
        pid = index.intern_prefix(b"p")
        result = native.reserve(pid, 0, b"ab", 64)
        assert result is not None and result[0] == bytes(2)
        a, b = memoryview(result[1]).cast("Q")
        arena.view(a).fill_(42)
        arena.view(b).fill_(43)
        assert index.finish_write(pid, 0, b"ab") == bytes(2)
        assert index.reserve_read(pid, 0, b"a", 1)[0] == bytes(1)
        assert index.unsafe_read(pid, 0, b"a")[1] == result[1][:8]
        assert native.evict(2, False) == result[1][8:]
        assert native.reserve(pid, 1, b"cd", 64) is None
        assert native.used() == 64 and native.allocation_count() == 1
        assert arena.view(a).tolist() == [42] * 64
        assert index.finish_read(pid, 0, b"a", 1) == bytes(1)
        assert native.evict(1, True) == result[1][:8]
        with pytest.raises(ValueError):
            arena.view(a)
        native.reclaim(result[1][:8])
        with pytest.raises(RuntimeError):
            native.reclaim(result[1][:8])
        assert native.used() == 0
        assert native.reserve(pid, 1, b"c", 128) is not None
        assert index.finish_write(pid, 1, b"c") == bytes(1)
        assert len(native.evict(1, False)) == 8
    finally:
        arena.close()
        pool.close()


def test_readers_listeners_and_staging(manager: PrototypeRustL1Manager) -> None:
    """Independent writes, partial failure, concurrent grants and listeners."""
    a, b = [ObjectKey(k, "m", 0) for k in (b"a", b"b")]
    events = Mock(spec=L1ManagerListener)
    manager.register_listener(events)
    layout = MemoryLayoutDesc([torch.Size([64])], [torch.uint8])
    manager.reserve_write([a], [False], layout)
    manager.reserve_write([b], [False], layout)
    assert manager.finish_write([a]) == {a: L1Error.SUCCESS}
    assert manager.get_staging_memory_usage() == 64
    assert manager.finish_write([a, b]) == {
        a: L1Error.KEY_NOT_EXIST,
        b: L1Error.SUCCESS,
    }
    events.on_l1_keys_write_finished.assert_called_with([b])

    def read(_: int) -> None:
        res = manager.reserve_read([a, b])
        for status, obj in res.values():
            assert status is L1Error.SUCCESS and obj is not None
            assert obj.raw_tensor is not None and obj.metadata.phy_size == 64
        assert manager.evict(1) == []
        assert manager.finish_read([a, b]) == {a: L1Error.SUCCESS, b: L1Error.SUCCESS}

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(read, range(16)))
    assert events.on_l1_keys_reserved_read.call_count == 16
    assert events.on_l1_keys_read_finished.call_count == 16
    assert set(manager.evict(2)) == {a, b}
    assert manager.memcheck()
