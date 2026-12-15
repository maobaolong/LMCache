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
        changes = l1.evict_lru(1.0, report=False)
        assert [(k.chunk_hash, gone, size) for k, gone, size in changes] == [
            (b"key", False, None)
        ]
    assert not staging.writer_is_active()
    assert l1.staging_bytes() == 0
    assert reader.read() == b"x"
    assert l1.residents(key) == [1]


def test_publication_retains_unmatched_writer_after_partial_success() -> None:
    l1 = native.RustDramL1(64, alignment=8, external=True, eviction="rust")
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


def test_native_eviction_uses_current_resident_index_after_reset() -> None:
    l1 = native.RustDramL1(64, alignment=8, external=True, eviction="rust")
    batch = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    for _ in range(3):
        l1.reset()
        rows = l1.reserve_write(batch, 8, [False, False], layout=object())
        l1.finish_write(batch, [handle for _, handle in rows])
        assert [key.chunk_hash for key, _, _ in l1.evict_lru(0.5)] == [b"b"]
        assert l1.residents(batch) == [8, None]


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


def test_ordered_read_leases_across_shards_and_duplicate_positions() -> None:
    n = 256
    l1 = native.RustDramL1(n * 8, alignment=8, external=True, eviction="rust")
    hashes = [i.to_bytes(32, "little") for i in range(n)]
    batch = native.ObjectKeyBatch(hashes, [0], "model")
    reservations = l1.reserve_write(batch, 1, [False] * n, layout=object())
    writers = [handle for _, handle in reservations]
    l1.finish_write(batch, writers)
    positions = [*reversed(range(n)), 42, 0, 42]
    selected = batch.select(positions)
    assert l1.lookup_prefix(selected, 0) == len(positions)
    leases = l1.read_locked_leases(selected)
    assert [lease.offset for lease in leases] == [writers[i].offset for i in positions]
    l1.finish_read_arrays(selected[:1], 1)
    assert l1.read_locked_leases(selected[::-1]) is None
    l1.finish_read_arrays(selected[1:], 1)
    assert l1.prefetch_locked_bytes() == 0


def test_recency_slots_reused_after_growth_do_not_revive_removed_keys() -> None:
    n = 512
    l1 = native.RustDramL1(n * 8, alignment=8, external=True, eviction="rust")
    hashes = [i.to_bytes(32, "little") for i in range(n)]
    original = native.ObjectKeyBatch(hashes, [0], "m", cache_salt="original")
    replacement = native.ObjectKeyBatch(hashes, [0], "m", cache_salt="replacement")
    for keys in (original, replacement):
        reservations = l1.reserve_write(keys, 1, [False] * n, layout=object())
        assert all(handle is not None for _, handle in reservations)
        l1.finish_write(keys, [handle for _, handle in reservations])
        del reservations
        if keys is replacement:
            l1.touch_policy_keys(original)
        l1.touch_policy_keys(keys[::2])
        removed = [key for key, _, _ in l1.evict_lru(1.0)]
        assert removed == list(keys[1::2][::-1]) + list(keys[::2][::-1])


def test_resident_eviction_skips_active_prefix_and_reuses_slots() -> None:
    l1 = native.RustDramL1(256, alignment=8, external=True, eviction="rust")
    batch = native.ObjectKeyBatch([b"a", b"b", b"c"], [0], "model")
    for _ in range(3):
        result = l1.reserve_write(batch, 8, [False] * 3, layout=object())
        assert (
            l1.finish_write(batch, [h for _, h in result])
            == [L1Error.SUCCESS.value] * 3
        )
        assert l1.reserve_read(batch[2:])[0][0] == L1Error.SUCCESS.value
        victims = l1.evict_lru(1.0)
        assert [key.chunk_hash for key, _, _ in victims] == [b"b", b"a"]
        assert l1.residents(batch) == [None, None, 8]
        l1.finish_read_by_key(batch[2:], 1)
        assert [key.chunk_hash for key, _, _ in l1.evict_lru(1.0)] == [b"c"]


@pytest.mark.parametrize("staged", [False, True])
def test_unobserved_eviction_respects_quota_and_locked_rows(staged: bool) -> None:
    l1 = native.RustDramL1(256, alignment=8, external=True, eviction="rust")
    batch = native.ObjectKeyBatch([b"a", b"b", b"c"], [0], "model")
    result = l1.reserve_write(batch, 8, [False] * 3, layout=object())
    l1.finish_write(batch, [h for _, h in result])
    l1.reserve_read(batch[2:])
    if staged:
        pending = native.ObjectKeyBatch([b"pending"], [0], "model")
        _, writer = l1.reserve_write(pending, 8, [False], layout=object())[0]
    assert l1.evict_lru(0.25 if staged else 0.5, report=False) == []
    if staged:
        assert writer.writer_is_active()
    assert l1.residents(batch) == [8, None, 8]
    assert [key.chunk_hash for key, _, _ in l1.evict_lru(1.0)] == [b"a"]


def test_read_positions_survive_replacement_slicing_and_cross_manager_use() -> None:
    keys = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    first = native.RustDramL1(128, alignment=8, external=True, eviction="rust")
    other = native.RustDramL1(128, alignment=8, external=True, eviction="rust")

    def publish(manager, batch, size):
        writes = manager.reserve_write(
            batch, size, [False] * len(batch), layout=object()
        )
        manager.finish_write(batch, [handle for _, handle in writes])

    publish(first, keys, 2)
    reads = first.reserve_read(keys)
    first.finish_read_by_key(keys, 1)
    assert len(first.evict_lru(1.0)) == 2
    publish(first, keys[::-1], 3)
    publish(other, keys[1:], 4)
    for manager, expected in ((first, [3, 3]), (other, [None, 4])):
        rows = manager.reserve_read(keys)
        assert [h.used_size if h else None for _, h in rows] == expected
        manager.finish_read_by_key(keys, 1)
    assert [h.used_size for _, h in reads] == [2, 2]


def test_cached_touches_do_not_promote_a_reused_slot() -> None:
    l1 = native.RustDramL1(128, alignment=8, external=True, eviction="rust")
    batch = native.ObjectKeyBatch([b"a", b"b", b"c"], [0], "model")
    touched = batch[2:]
    for keys in (batch, native.ObjectKeyBatch([b"x", b"y", b"z"], [0], "model")):
        writes = l1.reserve_write(keys, 1, [False] * 3, layout=object())
        l1.finish_write(keys, [h for _, h in writes])
        l1.touch_policy_keys(touched)
        l1.touch_policy_keys(touched)
        victims = [key.chunk_hash for key, _, _ in l1.evict_lru(1.0)]
        assert victims == ([b"b", b"a", b"c"] if keys is batch else [b"z", b"y", b"x"])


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


def test_interleaved_touch_prevents_tail_refresh() -> None:
    l1 = native.RustDramL1(128, alignment=8, external=True, eviction="rust")
    batch = native.ObjectKeyBatch([b"a", b"b", b"c"], [0], "model")
    first = l1.reserve_write(batch[:1], 1, [False], layout=object())
    l1.finish_write(batch[:1], [first[0][1]])
    rest = l1.reserve_write(batch[1:], 1, [False, False], layout=object())
    l1.touch_policy_keys(batch[:1])
    l1.finish_write(batch[1:], [h for _, h in rest])
    assert [k.chunk_hash for k, _, _ in l1.evict_lru(1.0)] == [b"a", b"c", b"b"]


def test_array_bridge_keeps_original_grant_contract() -> None:
    l1 = native.RustDramL1(256, alignment=8, external=True)
    keys = native.ObjectKeyBatch([b"a", b"b"], [0], "model")
    ok = L1Error.SUCCESS.value
    codes, writers = l1.reserve_writer_arrays(
        keys, 1, [False, False], "id", False, object()
    )
    assert codes == [ok, ok]
    assert l1.publish_writers(keys, writers, "id") == (codes, [])
    status, leases = l1.read_lease_arrays(keys, object(), 0, 1)
    assert not status and len(leases) == 2
    assert leases[0].get_size() == 1
    status, more = l1.read_lease_arrays(keys, object(), 0)
    assert not status and more[0] is not leases[0]
    assert l1.finish_read_arrays(keys, 1) == (codes, [])
