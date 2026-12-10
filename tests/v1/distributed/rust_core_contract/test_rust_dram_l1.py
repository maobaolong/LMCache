# SPDX-License-Identifier: Apache-2.0

"""Storage and lifetime contracts for the native DRAM L1."""

# Standard
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.error import L1Error

native = pytest.importorskip("lmcache.v1.distributed._rust_core")


def test_commit_visibility_and_reader_ownership() -> None:
    l1 = native.RustDramL1(64, alignment=8)
    batch = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    reservations = l1.reserve_write(batch, 3, [False, True])
    handles = [handle for _, handle in reservations]
    assert [code for code, _ in reservations] == [L1Error.SUCCESS.value] * 2
    assert l1.reserve_read(batch) == [(L1Error.KEY_NOT_EXIST.value, None)] * 2
    handles[0].write(b"one")
    handles[1].write(b"two")
    assert l1.finish_write(batch, handles) == [L1Error.SUCCESS.value] * 2
    with pytest.raises(RuntimeError, match="write reservation"):
        handles[0].write(b"bad")
    status = l1.reserve_read(batch, read_locks=2)
    readers = [handle for _, handle in status]
    assert [reader.read() for reader in readers] == [b"one", b"two"]
    assert l1.delete(batch) == [L1Error.KEY_IS_LOCKED.value] * 2
    assert l1.finish_read(batch, readers) == [L1Error.SUCCESS.value] * 2
    assert l1.finish_read(batch, readers) == [L1Error.SUCCESS.value] * 2
    assert l1.reserve_read(batch[1:]) == [(L1Error.KEY_NOT_EXIST.value, None)]
    assert readers[1].read() == b"two"


def test_retained_handle_prevents_reuse_after_delete() -> None:
    l1 = native.RustDramL1(8, alignment=8)
    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    _, handle = l1.reserve_write(batch, 8, [False])[0]
    handle.write(b"original")
    assert l1.finish_write(batch, [handle]) == [L1Error.SUCCESS.value]
    _, reader = l1.reserve_read(batch)[0]
    assert l1.delete(batch, force=True) == [L1Error.SUCCESS.value]
    assert l1.reserve_write(batch, 8, [False]) == [(L1Error.OUT_OF_MEMORY.value, None)]
    assert reader.read() == b"original"
    del handle, reader
    assert l1.memory_usage() == (0, 8)
    assert l1.reserve_write(batch, 8, [False])[0][0] == L1Error.SUCCESS.value


def test_write_expiry_cannot_publish_a_new_generation() -> None:
    l1 = native.RustDramL1(16, alignment=8, write_ttl_ms=50)
    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    _, old = l1.reserve_write(batch, 8, [False])[0]
    time.sleep(0.075)
    _, fresh = l1.reserve_write(batch, 8, [False])[0]
    assert l1.finish_write(batch, [old]) == [L1Error.KEY_IN_WRONG_STATE.value]
    with pytest.raises(RuntimeError, match="write reservation"):
        old.write(b"old-data")
    fresh.write(b"new-data")
    assert l1.finish_write(batch, [fresh]) == [L1Error.SUCCESS.value]
    assert l1.reserve_read(batch)[0][1].read() == b"new-data"


def test_failed_batch_reservation_rolls_back_the_pool() -> None:
    l1 = native.RustDramL1(8, alignment=8)
    batch = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    assert (
        l1.reserve_write(batch, 1, [False, False])
        == [(L1Error.OUT_OF_MEMORY.value, None)] * 2
    )
    assert l1.memory_usage() == (0, 8)


def test_racing_writer_tags_keep_the_first_committed_value() -> None:
    l1 = native.RustDramL1(16, alignment=8)
    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    _, first = l1.reserve_write(batch, 1, [False], "first")[0]
    _, second = l1.reserve_write(batch, 1, [False], "second")[0]
    first.write(b"a")
    second.write(b"b")
    assert l1.finish_write(batch, [second], "second") == [L1Error.SUCCESS.value]
    assert l1.finish_write(batch, [first], "first") == [L1Error.SUCCESS.value]
    assert l1.reserve_read(batch)[0][1].read() == b"b"


def test_unwritten_space_cannot_be_published() -> None:
    l1 = native.RustDramL1(8, alignment=8)
    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    _, handle = l1.reserve_write(batch, 8, [False])[0]
    assert l1.finish_write(batch, [handle]) == [L1Error.KEY_IN_WRONG_STATE.value]
    assert l1.reserve_read(batch) == [(L1Error.KEY_NOT_EXIST.value, None)]
    assert l1.finish_write_and_delete(batch, [handle]) == [L1Error.SUCCESS.value]
    del handle
    assert l1.memory_usage() == (0, 8)


def test_duplicate_key_does_not_consume_a_second_allocation() -> None:
    l1 = native.RustDramL1(8, alignment=8)
    batch = native.ObjectKeyBatch([b"a", b"a"], [0], "model")
    results = l1.reserve_write(batch, 8, [False, False])
    assert [code for code, _ in results] == [
        L1Error.SUCCESS.value,
        L1Error.KEY_NOT_WRITABLE.value,
    ]
    assert l1.memory_usage() == (8, 8)


def test_owner_drop_revokes_outstanding_write_grants() -> None:
    l1 = native.RustDramL1(8, alignment=8)
    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    _, handle = l1.reserve_write(batch, 8, [False])[0]
    del l1
    with pytest.raises(RuntimeError, match="write reservation"):
        handle.write(b"late-dma")


def test_admission_reserves_the_winning_resident_before_returning() -> None:
    l1 = native.RustDramL1(16, alignment=8)
    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    _, first = l1.reserve_write(batch, 1, [False], "first")[0]
    _, second = l1.reserve_write(batch, 1, [False], "second")[0]
    first.write(b"a")
    second.write(b"b")
    assert l1.finish_write(batch, [first], "first") == [L1Error.SUCCESS.value]
    result = l1.finish_write_and_reserve_read(batch, [second], tag="second")
    code, reader = result[0]
    assert code == L1Error.SUCCESS.value
    assert reader.read() == b"a"
    assert l1.delete(batch) == [L1Error.KEY_IS_LOCKED.value]
    assert l1.finish_read(batch, [reader]) == [L1Error.SUCCESS.value]
    assert l1.delete(batch) == [L1Error.SUCCESS.value]


def test_lookup_matches_identity_fields_across_independent_batches() -> None:
    l1 = native.RustDramL1(16, alignment=8)
    first = native.ObjectKeyBatch([b"shared"], [0], "model", cache_salt="first")
    second = native.ObjectKeyBatch([b"shared"], [0], "model", cache_salt="second")
    _, handle = l1.reserve_write(first, 1, [False])[0]
    handle.write(b"a")
    l1.finish_write(first, [handle])
    assert l1.reserve_read(second) == [(L1Error.KEY_NOT_EXIST.value, None)]
    lookup = native.ObjectKeyBatch([b"shared"], [0], "model", cache_salt="first")
    code, reader = l1.reserve_read(lookup)[0]
    assert code == L1Error.SUCCESS.value
    assert reader.read() == b"a"
