# SPDX-License-Identifier: Apache-2.0

"""Resident index tests with the same key and state objects used by L1."""

# Standard
import sys

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l1_manager.resident_index import ResidentIndex


def test_native_resident_index_lookup_update_and_delete() -> None:
    pytest.importorskip("lmcache.v1.common._rust_core")
    index = ResidentIndex[object]()
    key = ObjectKey(b"first", "model", 0, tags={"tenant": "a"})
    equal = ObjectKey(
        b"first", "model", 0, tags={"tenant": "a"}, extra_attributes={"l1_only": True}
    )
    other = ObjectKey(b"first", "model", 0, tags={"tenant": "b"})
    missing = ObjectKey(b"missing", "model", 0)
    first, second, replacement = object(), object(), object()

    index[key] = first
    index[other] = second
    assert index.lookup_many([missing, equal, other, equal]) == [
        None,
        first,
        second,
        first,
    ]
    index[equal] = replacement
    assert list(index.items()) == [(key, replacement), (other, second)]
    assert list(index.keys())[0] is key
    assert index.pop(equal) is replacement
    assert index.lookup_many([key, other]) == [None, second]
    index.clear()
    assert not index
    with pytest.raises(KeyError):
        del index[missing]


def test_resident_index_accepts_mixed_python_keys() -> None:
    pytest.importorskip("lmcache.v1.common._rust_core")

    class CustomModel(str):
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            return other == "model"

    index = ResidentIndex[object]()
    key = ObjectKey(b"chunk", "model", 0)
    custom = ObjectKey(b"chunk", CustomModel("model"), 0)
    entry = object()

    index[key] = entry
    assert index.lookup_many([key, custom]) == [entry, entry]
    del index[custom]
    assert key not in index


def test_native_resident_index_distinguishes_hash_collisions() -> None:
    pytest.importorskip("lmcache.v1.common._rust_core")
    first = ObjectKey(b"chunk", "model", 0)
    second = ObjectKey(b"chunk", "model", sys.hash_info.modulus)
    assert hash(first) == hash(second)
    assert first != second

    index = ResidentIndex[int]()
    index[first] = 1
    index[second] = 2
    assert index.lookup_many([first, second]) == [1, 2]
    del index[first]
    assert index.lookup_many([first, second]) == [None, 2]


def test_l1_batch_reservation_preserves_staging_and_lock_lifetime() -> None:
    size = 1024 * 1024
    manager = DramL1Manager(
        L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=size,
                init_size_in_bytes=size,
                use_lazy=False,
                align_bytes=4096,
            ),
            write_ttl_seconds=60,
            read_ttl_seconds=60,
        )
    )
    layout = MemoryLayoutDesc([torch.Size([1])], [torch.uint8])
    resident = ObjectKey(b"resident", "model", 0)
    staged = ObjectKey(b"staged", "model", 0)
    missing = ObjectKey(b"missing", "model", 0)
    try:
        reserved = manager.reserve_write([resident, staged], [False, False], layout)
        assert reserved[resident][0] == L1Error.SUCCESS
        assert reserved[staged][0] == L1Error.SUCCESS
        assert manager.finish_write([resident])[resident] == L1Error.SUCCESS
        query = [staged, resident, missing, resident]
        result = manager.reserve_read(query)
        assert result == {
            staged: (L1Error.KEY_NOT_EXIST, None),
            resident: reserved[resident],
            missing: (L1Error.KEY_NOT_EXIST, None),
        }
        assert result[resident][1] is reserved[resident][1]
        assert manager.finish_read([resident])[resident] == L1Error.SUCCESS
        assert manager.delete([resident])[resident] == L1Error.KEY_IS_LOCKED
        assert manager.finish_read([resident])[resident] == L1Error.SUCCESS
        assert manager.delete([resident])[resident] == L1Error.SUCCESS
        assert manager.reserve_read([resident])[resident] == (
            L1Error.KEY_NOT_EXIST,
            None,
        )
    finally:
        manager.close()
