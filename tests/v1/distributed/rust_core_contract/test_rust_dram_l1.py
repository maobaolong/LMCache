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


def test_selected_packed_batch_survives_fragmented_allocation_failure() -> None:
    core = native.RustDramL1(32, alignment=8, segment=16)
    batch = native.ObjectKeyBatch.from_packed(
        b"aabbccdd", 2, 0, 4, [0], "model", 0, "", {}
    )
    selected = batch[::-1].select([0, 2])
    rows = core.reserve_write(selected, 8, [False, False])
    writers = [handle for _, handle in rows]
    for i, handle in enumerate(writers):
        handle.write(bytes([i]) * 8)
    assert core.finish_write(selected, writers) == [L1Error.SUCCESS.value] * 2
    del rows, writers, handle
    assert core.delete(selected[:1]) == [L1Error.SUCCESS.value]
    # The 24 free bytes are split across two registration segments.
    assert core.reserve_write(batch[:1], 17, [False]) == [
        (L1Error.OUT_OF_MEMORY.value, None)
    ]
    assert core.memory_usage() == (8, 32)
    assert core.reserve_read(batch[1:2])[0][1].read() == b"\x01" * 8
    assert all(
        h is not None for _, h in core.reserve_write(batch[::2], 8, [False, False])
    )


def test_publication_reports_only_successful_losing_positions() -> None:
    core = native.RustDramL1(32, alignment=8)
    batch = native.ObjectKeyBatch([b"a", b"b", b"c"], [0], "model")
    first = core.reserve_write(batch[:1], 1, [False])[0][1]
    second = [h for _, h in core.reserve_write(batch, 1, [False] * 3, "other")]
    first.write(b"a")
    second[0].write(b"x")
    second[1].write(b"b")
    assert core.finish_write(batch[:1], [first]) == [L1Error.SUCCESS.value]
    codes, conflicts = core.publish_writers(batch, second, "other")
    assert codes == [
        L1Error.SUCCESS.value,
        L1Error.SUCCESS.value,
        L1Error.KEY_IN_WRONG_STATE.value,
    ]
    assert conflicts == [0]
    assert core.staging_bytes() == 1
    assert [h.read() for _, h in core.reserve_read(batch[:2])] == [b"a", b"b"]


def test_published_payload_uses_the_step_two_read_handle() -> None:
    core = native.RustDramL1(8, alignment=8)
    batch = native.ObjectKeyBatch.from_packed(
        b"ab", 1, 0, 2, [0], "m", 0, "", {}
    ).select([1])
    writer = core.reserve_write(batch, 3, [False])[0][1]
    assert not isinstance(writer, native.MemoryHandle)
    writer.write(b"abc")
    reader = core.finish_write_and_reserve_read(batch, [writer])[0][1]
    assert type(reader) is native.MemoryHandle
    assert (reader.offset, reader.extent, reader.used_size) == (0, 8, 3)
    assert reader.read() == b"abc" and not hasattr(reader, "write")
    assert core.finish_read(batch, [reader]) == [L1Error.SUCCESS.value]
    del writer
    core.delete(batch)
    assert reader.read() == b"abc" and core.memory_usage() == (8, 8)
    del reader
    assert core.memory_usage() == (0, 8)


def test_publication_retains_unmatched_writer_after_partial_success() -> None:
    l1 = native.RustDramL1(64, alignment=8, external=True)
    batch = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    _, leases = l1.reserve_writer_leases(
        batch, 8, [False, False], "store", False, object(), object(), 0
    )
    success = L1Error.SUCCESS.value
    wrong = L1Error.KEY_IN_WRONG_STATE.value
    assert l1.publish_writer_leases(batch, [leases[0]] * 2, "store") == (
        [success, wrong],
        [],
    )
    assert l1.residents(batch) == [8, None]
    assert l1.publish_writer_leases(batch[1:], leases[1:], "store") == ([success], [])
    assert l1.residents(batch) == [8, 8]


def test_planned_release_handles_overlapping_expiration_and_duplicates() -> None:
    l1 = native.RustDramL1(128, alignment=8, external=True, read_ttl_ms=100)
    keys = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    writes = l1.reserve_write(keys, 1, [False] * 2, layout=object())
    l1.finish_write(keys, [h for _, h in writes])
    ok = L1Error.SUCCESS.value
    expired = L1Error.KEY_IN_WRONG_STATE.value
    l1.reserve_read(keys)
    time.sleep(0.12)
    l1.reserve_read(keys[:1])
    codes, deleted = l1._release_public(keys, 1)
    assert list(codes) == [ok, expired] and not deleted
    duplicates = keys.select([0, 0, 1])
    l1.reserve_read(duplicates)
    codes, deleted = l1._release_public(duplicates, 2)
    assert list(codes) == [ok, expired, ok] and not deleted
