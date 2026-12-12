# SPDX-License-Identifier: Apache-2.0

# Standard
from collections.abc import Iterator

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager.prototype_rust import PrototypeRustL1Manager


@pytest.fixture
def manager() -> Iterator[PrototypeRustL1Manager]:
    pytest.importorskip("lmcache_l1_index_rs")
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
    assert manager.evict(2) == [other]
    assert manager.get_memory_usage()[0] == 64
    assert manager.finish_read([key]) == {key: L1Error.SUCCESS}
    assert manager.evict(2) == [key]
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
    with pytest.raises(NotImplementedError):
        manager.finish_write_and_delete([key])
    assert manager.evict(1) == []
    manager.clear(force=True)
    assert manager.get_memory_usage()[0] == 0
    assert manager.report_status()["total_object_count"] == 0
    assert manager.reserve_write([key], [False], layout)[key][0] is L1Error.SUCCESS
