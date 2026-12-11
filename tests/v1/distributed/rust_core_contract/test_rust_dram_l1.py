# SPDX-License-Identifier: Apache-2.0

"""Storage and lifetime contracts for the native DRAM L1."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from struct import unpack
from threading import Barrier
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


@pytest.mark.parametrize("eviction", ["python", "rust"])
def test_temporary_reader_releases_resident_while_another_writer_is_staged(
    eviction: str,
) -> None:
    l1 = native.RustDramL1(16, alignment=8, eviction=eviction)
    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    _, old = l1.reserve_write(batch, 3, [True], "first")[0]
    old.write(b"old")
    assert l1.finish_write(batch, [old], "first") == [L1Error.SUCCESS.value]
    _, reader = l1.reserve_read(batch)[0]
    _, new = l1.reserve_write(batch, 3, [False], "second", allow_resident=True)[0]
    new.write(b"new")

    assert l1.finish_read(batch, [reader]) == [L1Error.SUCCESS.value]
    assert l1.residents(batch) == [None]
    assert l1.staging_bytes() == 3
    assert l1.finish_write(batch, [old], "second") == [L1Error.KEY_IN_WRONG_STATE.value]
    assert l1.finish_write(batch, [new], "second") == [L1Error.SUCCESS.value]
    assert l1.staging_bytes() == 0
    assert l1.reserve_read(batch)[0][1].read() == b"new"
    assert reader.read() == b"old"


@pytest.mark.parametrize("eviction", ["python", "rust"])
def test_write_expiry_cannot_publish_a_new_generation(eviction: str) -> None:
    l1 = native.RustDramL1(16, alignment=8, write_ttl_ms=50, eviction=eviction)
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


@pytest.mark.parametrize("eviction", ["python", "rust"])
def test_failed_batch_reservation_rolls_back_the_pool(eviction: str) -> None:
    l1 = native.RustDramL1(8, alignment=8, eviction=eviction)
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


@pytest.mark.parametrize("eviction", ["python", "rust"])
def test_duplicate_key_does_not_consume_a_second_allocation(eviction: str) -> None:
    l1 = native.RustDramL1(8, alignment=8, eviction=eviction)
    batch = native.ObjectKeyBatch([b"a", b"a"], [0], "model")
    results = l1.reserve_write(batch, 8, [False, False])
    assert [code for code, _ in results] == [
        L1Error.SUCCESS.value,
        L1Error.KEY_NOT_WRITABLE.value,
    ]
    assert l1.memory_usage() == (8, 8)


def test_packed_writers_race_for_each_key_and_can_abort() -> None:
    count = 128
    l1 = native.RustDramL1(count * 16, alignment=8, external=True, eviction="rust")
    batch = native.ObjectKeyBatch(
        [i.to_bytes(2, "little") for i in range(count)], [0], "model"
    )
    start = Barrier(2)
    layout = object()

    def reserve():
        start.wait(timeout=5)
        return [
            handle
            for _, handle in l1.reserve_write(
                batch, 8, [False] * count, "shared", layout=layout
            )
        ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(reserve)
        second = executor.submit(reserve)
        left, right = first.result(timeout=5), second.result(timeout=5)
    assert all((a is None) != (b is None) for a, b in zip(left, right, strict=True))
    assert l1.staging_bytes() == count * 8
    assert l1.memory_usage() == (count * 8, count * 16)
    codes = l1.finish_write_and_delete(batch, left, "shared")
    codes += l1.finish_write_and_delete(batch, right, "shared")
    assert codes.count(L1Error.SUCCESS.value) == count
    assert l1.staging_bytes() == 0
    del first, second, left, right
    assert l1.memory_usage() == (0, count * 16)


def test_counted_eviction_keeps_a_released_lease_alive() -> None:
    l1 = native.RustDramL1(16, alignment=8, external=True, eviction="rust")
    keys = native.ObjectKeyBatch([b"hot", b"cold"], [0], "model")
    handles = [
        handle
        for _, handle in l1.reserve_write(keys, 8, [False, False], layout=object())
    ]
    assert l1.finish_write(keys, handles) == [L1Error.SUCCESS.value] * 2
    del handles
    assert l1.lookup_prefix(keys, 0) == 2
    read = l1.read_lease_batch(keys)
    assert len(read) == 2
    assert l1.evict_lru(1.0, count=1) == []
    l1.finish_read_arrays(keys, 1)
    assert [key.chunk_hash for key, _, _ in l1.evict_lru(1.0, count=1)] == [b"cold"]
    assert l1.memory_usage() == (16, 16)
    del read
    assert l1.memory_usage() == (8, 16)
    assert [key.chunk_hash for key, _, _ in l1.evict_lru(1.0, count=1)] == [b"hot"]
    assert l1.memory_usage() == (0, 16)


def test_packed_regions_and_completion_support_batch_views_across_indexes() -> None:
    batch = native.ObjectKeyBatch([b"a", b"b", b"c"], [0], "model")
    layout = object()
    for index in range(2):
        l1 = native.RustDramL1(64, alignment=8, external=True, eviction="rust")
        writers = l1.reserve_write_leases(batch, 8, "owner", layout)
        assert l1.finish_write_leases(batch, writers, "owner", True) == bytes(
            [L1Error.SUCCESS.value] * 3
        )
        view = batch.select([2, 0])
        assert l1.lookup_prefix(view, 0) == 2
        read = l1.read_lease_batch(view)
        assert read is not None
        offset = 4096 + index * 4096
        columns = tuple(unpack("=2Q", col) for col in read.host_region_columns(offset))
        assert list(zip(*columns, strict=False)) == read.host_regions(offset)
        assert read.total_used_size() == 16
        assert l1.finish_read_arrays(view, 1)[0] == [L1Error.SUCCESS.value] * 2


def test_packed_completion_rejects_reordered_keys_and_reused_slots() -> None:
    l1 = native.RustDramL1(32, alignment=8, external=True, eviction="rust")
    batch = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    layout = object()
    writers = l1.reserve_write_leases(batch, 8, "owner", layout)
    wrong_state = bytes([L1Error.KEY_IN_WRONG_STATE.value] * 2)
    success = bytes([L1Error.SUCCESS.value] * 2)

    assert l1.finish_write_leases(batch[::-1], writers, "owner", True) == wrong_state
    assert l1.finish_write_leases(batch, writers, "owner", False) == success
    replacement = l1.reserve_write_leases(batch, 8, "owner", layout)
    assert l1.finish_write_leases(batch, writers, "owner", True) == wrong_state
    assert l1.residents(batch) == [None, None]
    assert l1.finish_write_leases(batch, replacement, "owner", True) == success


def test_old_read_batch_does_not_use_recycled_slots_for_other_keys() -> None:
    count = 128
    l1 = native.RustDramL1(count * 8, alignment=8, external=True, eviction="rust")
    batches = [
        native.ObjectKeyBatch(
            [i.to_bytes(2, "little") for i in range(count)], [rank], "model"
        )
        for rank in range(2)
    ]
    success = [L1Error.SUCCESS.value] * count
    for batch in batches:
        writers = l1.reserve_write_leases(batch, 8, "owner", object())
        assert l1.finish_write_leases(batch, writers, "owner", True) == bytes(success)
        del writers
        assert l1.lookup_prefix(batch, 0) == count
        if batch is batches[0]:
            assert l1.finish_read_arrays(batch, 1)[0] == success
            assert len(l1.evict_lru(1.0, count=count)) == count

    assert l1.read_lease_batch(batches[0]) is None
    assert (
        l1.finish_read_arrays(batches[0], 1)[0] == [L1Error.KEY_NOT_EXIST.value] * count
    )
    assert l1.read_lease_batch(batches[1]) is not None


def test_one_packed_writer_keeps_only_its_own_buffer_after_abort() -> None:
    count = 129
    l1 = native.RustDramL1(count * 8, alignment=8, external=True, eviction="rust")
    batch = native.ObjectKeyBatch(
        [i.to_bytes(2, "little") for i in range(count)], [0], "model"
    )
    layout = object()
    writers = l1.reserve_write_leases(batch, 8, "owner", layout)
    handle = writers.handles()[-1]
    assert l1.finish_write_leases(batch, writers, "owner", False) == bytes(
        [L1Error.SUCCESS.value] * count
    )
    del writers

    assert l1.memory_usage() == (8, count * 8)
    assert not handle.writer_is_active()
    with pytest.raises(RuntimeError, match="no live write reservation"):
        handle.set_used_size(1)
    del handle
    assert l1.memory_usage() == (0, count * 8)


def test_packed_success_only_skips_keys_owned_by_another_batch() -> None:
    l1 = native.RustDramL1(16, alignment=8, external=True, eviction="rust")
    keys = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    layout = object()
    owner = l1.reserve_write_leases(keys[:1], 8, "owner", layout)
    rejected = l1.reserve_write_leases(keys[:1], 8, "owner", layout)
    assert l1.finish_write_leases(keys[:1], rejected, "owner", True) == bytes(
        [L1Error.KEY_IN_WRONG_STATE.value]
    )
    assert l1.finish_write_leases(
        keys[:1], rejected, "owner", True, success_only=True
    ) == bytes([L1Error.KEY_NOT_EXIST.value])

    mixed = l1.reserve_write_leases(keys, 8, "owner", layout)
    assert l1.finish_write_leases(
        keys, mixed, "owner", True, success_only=True
    ) == bytes([L1Error.KEY_NOT_EXIST.value, L1Error.SUCCESS.value])
    assert l1.residents(keys) == [None, 8]
    assert l1.finish_write_leases(keys[:1], owner, "owner", True) == bytes(
        [L1Error.SUCCESS.value]
    )


def test_owner_drop_revokes_outstanding_write_grants() -> None:
    l1 = native.RustDramL1(8, alignment=8)
    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    _, handle = l1.reserve_write(batch, 8, [False])[0]
    del l1
    with pytest.raises(RuntimeError, match="write reservation"):
        handle.write(b"late-dma")


@pytest.mark.parametrize("eviction", ["python", "rust"])
def test_admission_reserves_the_winning_resident_before_returning(
    eviction: str,
) -> None:
    l1 = native.RustDramL1(16, alignment=8, eviction=eviction)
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


def test_queued_eviction_rejects_stale_and_locked_commands() -> None:
    l1 = native.RustDramL1(32, alignment=8, eviction="queued")
    batch = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    handles = [handle for _, handle in l1.reserve_write(batch, 1, [False, False])]
    for handle in handles:
        handle.write(b"x")
    l1.finish_write(batch, handles)
    (created,) = [
        events for kind, events in l1.poll_policy_events() if kind == "created"
    ]
    versions = [version for _, version in created]

    _, reader = l1.reserve_read(batch[1:])[0]
    l1.touch_policy_keys(batch[:1])
    assert l1.apply_eviction(batch, versions) == []
    l1.finish_read(batch[1:], [reader])

    ((_, touched),) = l1.poll_policy_events()
    assert len(l1.apply_eviction(batch[:1], [touched[0][1]])) == 1
    _, replacement = l1.reserve_write(batch[:1], 1, [False])[0]
    replacement.write(b"y")
    l1.finish_write(batch[:1], [replacement])
    assert l1.apply_eviction(batch[:1], [touched[0][1]]) == []
    assert l1.residents(batch) == [1, 1]


def test_queued_snapshot_preserves_staging_and_latest_versions() -> None:
    l1 = native.RustDramL1(32, alignment=8, eviction="queued")
    batch = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    handles = [handle for _, handle in l1.reserve_write(batch, 1, [False, False])]
    handles[0].write(b"x")
    l1.finish_write(batch[:1], handles[:1])
    l1.poll_policy_events()

    duplicate = native.ObjectKeyBatch([b"a", b"a"], [0], "model")
    l1.touch_policy_keys(duplicate)
    ((kind, touched),) = l1.poll_policy_events()
    assert kind == "touched"
    assert len({version for _, version in touched}) == 1

    l1.touch_policy_keys(native.ObjectKeyBatch([b"a"] * 16_385, [0], "model"))
    marker, reserved, created = l1.poll_policy_events()
    assert marker == ("snapshot", [])
    assert reserved[0] == "reserved"
    assert [key.chunk_hash for key, _ in reserved[1]] == [b"b"]
    assert created[0] == "created"
    assert [key.chunk_hash for key, _ in created[1]] == [b"a"]
    assert l1.poll_policy_events() == []


@pytest.mark.parametrize("mode", ["queued", "rust"])
def test_policy_reaps_expired_staging_without_deleting_a_live_read(mode: str) -> None:
    l1 = native.RustDramL1(32, alignment=8, write_ttl_ms=80, eviction=mode)
    key = native.ObjectKeyBatch([b"key"], [0], "model")
    _, writer = l1.reserve_write(key, 1, [False])[0]
    writer.write(b"x")
    assert l1.finish_write(key, [writer]) == [L1Error.SUCCESS.value]
    _, reader = l1.reserve_read(key)[0]
    _, staging = l1.reserve_write(key, 1, [False], tag="other", allow_resident=True)[0]
    time.sleep(0.1)
    if mode == "queued":
        _, events = l1.poll_policy_events()[-1]
        l1.apply_eviction(key, [events[0][1]])
    else:
        l1.evict_lru(1.0)
    assert not staging.writer_is_active()
    assert l1.staging_bytes() == 0
    assert reader.read() == b"x"
    assert l1.residents(key) == [1]


def test_native_lookup_retains_and_touches_only_the_prefix() -> None:
    l1 = native.RustDramL1(64, alignment=8, external=True, eviction="rust")
    resident = native.ObjectKeyBatch([b"a", b"b", b"d", b"e"], [0], "model")
    reservations = l1.reserve_write(resident, 1, [False] * 4, layout=object())
    writers = [handle for _, handle in reservations]
    l1.finish_write(resident, writers)
    del reservations, writers

    request = native.ObjectKeyBatch([b"a", b"b", b"missing", b"d"], [0], "model")
    assert l1.lookup_prefix(request, 1) == 1
    assert l1.prefetch_locked_bytes() == 1
    assert l1.read_locked_leases(request[:1]) is None
    assert l1.read_locked_leases(request[1:2]) is not None
    assert l1.read_locked_leases(request[3:]) is None
    l1.finish_read_arrays(request[1:2], 1)
    assert l1.prefetch_locked_bytes() == 0

    assert [key.chunk_hash for key, _, _ in l1.evict_lru(1.0)] == [
        b"e",
        b"d",
        b"b",
        b"a",
    ]


@pytest.mark.parametrize("temporary", [False, True])
@pytest.mark.parametrize("packed_status", [False, True])
def test_native_lookup_large_prefix_preserves_positions(
    temporary: bool, packed_status: bool
) -> None:
    l1 = native.RustDramL1(1024, alignment=8, external=True, eviction="rust")
    hashes = [i.to_bytes(2, "little") for i in range(64)]
    missing = 37
    resident_hashes = hashes[:missing] + hashes[missing + 1 :]
    resident = native.ObjectKeyBatch(resident_hashes, [0], "model")
    flags = [temporary] + [False] * (len(resident_hashes) - 1)
    reservations = l1.reserve_write(resident, 1, flags, layout=object())
    writers = [handle for _, handle in reservations]
    l1.finish_write(resident, writers)
    expected_offsets = [handle.offset for handle in writers[:missing]]
    del reservations, writers

    batch = native.ObjectKeyBatch(hashes, [0], "model")
    assert l1.lookup_prefix(batch, 0) == missing
    leases = l1.read_locked_leases(batch[:missing])
    assert [lease.offset for lease in leases] == expected_offsets
    assert l1.read_locked_leases(batch[missing + 1 :]) is None
    if packed_status:
        codes, deleted = l1.finish_read_bytes(batch[:missing], 1)
        assert isinstance(codes, bytes)
    else:
        codes, deleted = l1.finish_read_arrays(batch[:missing], 1)
        assert isinstance(codes, list)
    assert list(codes) == [L1Error.SUCCESS.value] * missing
    assert deleted == ([(0, 1)] if temporary else [])
    assert l1.prefetch_locked_bytes() == 0

    # Untouched chunks keep their previous recency, followed by the hit prefix.
    expected = hashes[missing + 1 :][::-1] + hashes[int(temporary) : missing][::-1]
    assert [key.chunk_hash for key, _, _ in l1.evict_lru(1.0)] == expected


def test_expired_native_release_cannot_consume_renewed_reads() -> None:
    l1 = native.RustDramL1(64, alignment=8, external=True, read_ttl_ms=100)
    keys = native.ObjectKeyBatch([b"a", b"z"], [0], "model")
    reservations = l1.reserve_write(keys, 1, [False] * 2, layout=object())
    l1.finish_write(keys, [handle for _, handle in reservations])
    first = l1.new_read_deadline()
    assert l1.lookup_prefix(keys, 0) == 2
    time.sleep(0.12)
    second = l1.new_read_deadline()
    assert l1.lookup_prefix(keys, 0) == 2
    l1.finish_read_arrays(keys, 1, first)
    assert l1.read_locked_leases(keys, second) is not None
    l1.finish_read_arrays(keys, 1, second)
    assert l1.read_locked_leases(keys, second) is None
