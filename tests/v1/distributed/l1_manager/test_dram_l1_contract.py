# SPDX-License-Identifier: Apache-2.0
"""Public DRAM L1 contract shared by both configured implementations."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from typing import Literal
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import DRAML1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l1_manager import create_l1_manager

Backend = Literal["python", "rust"]
_BLOCK = 4096
_LAYOUT = MemoryLayoutDesc([torch.Size([16])], [torch.uint8])


@pytest.fixture(params=["python", "rust"])
def implementation(request: pytest.FixtureRequest) -> Backend:
    if request.param == "rust":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
        return "rust"
    return "python"


@contextmanager
def _pool(
    implementation: Backend, *, blocks: int = 4, ttl: int = 300
) -> Iterator[L1ManagerInterface]:
    config = DRAML1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            blocks * _BLOCK, use_lazy=False, align_bytes=_BLOCK, shm_name=""
        ),
        implementation=implementation,
        read_ttl_seconds=ttl,
        write_ttl_seconds=ttl,
    )
    manager = create_l1_manager(config)
    try:
        yield manager
    finally:
        manager.close()


@pytest.fixture
def l1(implementation: Backend) -> Iterator[L1ManagerInterface]:
    with _pool(implementation) as manager:
        yield manager


def _write(l1: L1ManagerInterface, key: ObjectKey, value: int, tag: str) -> None:
    code, obj = l1.reserve_write([key], [False], _LAYOUT, tag)[key]
    assert code == L1Error.SUCCESS and obj is not None
    tensor = obj.raw_tensor
    assert tensor is not None
    tensor.fill_(value)
    assert l1.finish_write([key], tag) == {key: L1Error.SUCCESS}


def test_locked_views_preserve_address_layout_and_read_counts(
    l1: L1ManagerInterface,
) -> None:
    key = ObjectKey(b"temporary", "contract", 0)
    assert l1.reserve_read([key])[key] == (L1Error.KEY_NOT_EXIST, None)
    code, writer = l1.reserve_write([key], [True], _LAYOUT)[key]
    assert code == L1Error.SUCCESS and writer is not None
    tensor = writer.raw_tensor
    assert tensor is not None
    tensor.fill_(42)
    assert l1.unsafe_read([key])[key] == (L1Error.KEY_NOT_EXIST, None)
    assert l1.finish_write([key])[key] == L1Error.SUCCESS
    assert l1.unsafe_read([key])[key] == (L1Error.KEY_NOT_READABLE, None)

    code, held = l1.reserve_read([key], read_locks=2)[key]
    assert code == L1Error.SUCCESS and held is not None
    code, view = l1.unsafe_read([key])[key]
    assert code == L1Error.SUCCESS and view is not None
    assert view.data_ptr == held.data_ptr
    assert view.get_shapes() == held.get_shapes() == _LAYOUT.shapes
    assert view.get_dtypes() == held.get_dtypes() == _LAYOUT.dtypes
    assert bytes(view.byte_array) == bytes([42]) * 16
    assert view.get_l1_manager() == held.get_l1_manager() == l1.l1_manager_id
    l1.track_prefetch_locked([key, key])
    assert l1.get_prefetch_locked_bytes() == 16
    assert l1.delete([key])[key] == L1Error.KEY_IS_LOCKED
    assert l1.finish_read([key])[key] == L1Error.SUCCESS
    assert l1.unsafe_read([key])[key][0] == L1Error.SUCCESS
    assert l1.get_prefetch_locked_bytes() == 16
    assert l1.finish_read([key])[key] == L1Error.SUCCESS
    assert l1.unsafe_read([key])[key] == (L1Error.KEY_NOT_EXIST, None)
    assert l1.get_prefetch_locked_bytes() == 0


def test_tagged_writes_keep_first_admission_and_allow_abort(
    l1: L1ManagerInterface,
) -> None:
    key = ObjectKey(b"race", "contract", 0)
    code, first = l1.reserve_write([key], [False], _LAYOUT, "first")[key]
    assert code == L1Error.SUCCESS and first is not None
    assert l1.reserve_write([key], [False], _LAYOUT, "first")[key] == (
        L1Error.KEY_NOT_WRITABLE,
        None,
    )
    code, second = l1.reserve_write([key], [False], _LAYOUT, "second")[key]
    assert code == L1Error.SUCCESS and second is not None
    assert first.data_ptr != second.data_ptr
    assert first.raw_tensor is not None and second.raw_tensor is not None
    first.raw_tensor.fill_(5)
    second.raw_tensor.fill_(9)
    first.set_used_size(8)
    assert l1.get_staging_memory_usage() == 32
    code, view = l1.finish_write_and_reserve_read([key], 1, "first")[key]
    assert code == L1Error.SUCCESS and view is not None
    assert bytes(view.byte_array) == bytes([5]) * 8
    assert l1.finish_write([key], "second")[key] == L1Error.SUCCESS
    assert l1.get_staging_memory_usage() == 0
    code, resident = l1.unsafe_read([key])[key]
    assert code == L1Error.SUCCESS and resident is not None
    assert resident.data_ptr == view.data_ptr
    assert bytes(resident.byte_array) == bytes([5]) * 8
    assert l1.finish_read([key])[key] == L1Error.SUCCESS

    code, staged = l1.reserve_write(
        [key], [False], _LAYOUT, "abort", allow_resident=True
    )[key]
    assert code == L1Error.SUCCESS and staged is not None
    assert l1.finish_write_and_delete([key], "abort")[key] == L1Error.SUCCESS
    assert l1.get_staging_memory_usage() == 0
    assert l1.unsafe_read([key])[key] == (L1Error.KEY_NOT_READABLE, None)


def test_failed_batch_keeps_capacity_reusable(implementation: Backend) -> None:
    keys = [ObjectKey(bytes([index]), "contract", 0) for index in range(3)]
    with _pool(implementation, blocks=2) as l1:
        assert l1.reserve_write(keys, [False] * len(keys), _LAYOUT) == dict.fromkeys(
            keys, (L1Error.OUT_OF_MEMORY, None)
        )
        assert l1.get_memory_usage() == (0, 2 * _BLOCK)
        assert l1.get_staging_memory_usage() == 0
        _write(l1, keys[0], 1, "retry")
        assert l1.delete([keys[0]]) == {keys[0]: L1Error.SUCCESS}
        assert l1.get_memory_usage() == (0, 2 * _BLOCK)


def test_expired_reads_and_writes_are_evictable(implementation: Backend) -> None:
    locked, staged = [ObjectKey(name, "contract", 0) for name in (b"read", b"write")]
    with _pool(implementation, ttl=1) as l1:
        _write(l1, locked, 1, "initial")
        assert l1.reserve_read([locked])[locked][0] == L1Error.SUCCESS
        assert l1.reserve_write([staged], [False], _LAYOUT, "abandoned")[staged][0] == (
            L1Error.SUCCESS
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if l1.is_key_evictable(locked) and l1.is_key_evictable(staged):
                break
            time.sleep(0.01)
        assert l1.is_key_evictable(locked) and l1.is_key_evictable(staged)
        assert l1.unsafe_read([locked])[locked] == (L1Error.KEY_NOT_READABLE, None)
        assert l1.finish_read([locked])[locked] == L1Error.KEY_IN_WRONG_STATE
        assert (
            l1.finish_write([staged], "abandoned")[staged] == L1Error.KEY_IN_WRONG_STATE
        )
        assert l1.delete([locked, staged]) == {
            locked: L1Error.SUCCESS,
            staged: L1Error.SUCCESS,
        }
        assert l1.get_memory_usage()[0] == l1.get_staging_memory_usage() == 0


def test_concurrent_readers_keep_object_locked(l1: L1ManagerInterface) -> None:
    key = ObjectKey(b"readers", "contract", 0)
    _write(l1, key, 11, "initial")
    ready = Barrier(4, timeout=5)
    release = Barrier(4, timeout=5)

    def read() -> bytes:
        code, view = l1.reserve_read([key])[key]
        assert code == L1Error.SUCCESS and view is not None
        ready.wait()
        release.wait()
        data = bytes(view.byte_array)
        assert l1.finish_read([key])[key] == L1Error.SUCCESS
        return data

    with ThreadPoolExecutor(max_workers=3) as workers:
        pending = [workers.submit(read) for _ in range(3)]
        ready.wait()
        try:
            assert l1.delete([key])[key] == L1Error.KEY_IS_LOCKED
        finally:
            release.wait()
        assert [future.result(timeout=5) for future in pending] == [
            bytes([11]) * 16
        ] * 3
    assert l1.delete([key])[key] == L1Error.SUCCESS
