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
        l1.evict_lru(1.0)
    assert not staging.writer_is_active()
    assert l1.staging_bytes() == 0
    assert reader.read() == b"x"
    assert l1.residents(key) == [1]


def test_native_lru_skips_superseded_ticks_and_reused_slots() -> None:
    l1 = native.RustDramL1(64, alignment=8, eviction="rust")
    a = native.ObjectKeyBatch([b"a" * 32], [0], "model")
    b = native.ObjectKeyBatch([b"b" * 33], [0], "model")
    c = native.ObjectKeyBatch([b"c" * 32], [0], "model")

    def admit(batch: object) -> None:
        code, writer = l1.reserve_write(batch, 1, [False])[0]
        assert code == L1Error.SUCCESS.value
        writer.write(b"x")
        assert l1.finish_write(batch, [writer]) == [L1Error.SUCCESS.value]

    admit(a)
    admit(b)
    for _ in range(200):
        l1.touch_policy_keys(a)
    assert l1.delete(b) == [L1Error.SUCCESS.value]
    admit(c)
    reader_code, reader = l1.reserve_read(a)[0]
    assert reader_code == L1Error.SUCCESS.value
    assert [key.chunk_hash for key, _, _ in l1.evict_lru(0.5)] == [b"c" * 32]
    assert l1.residents(a) == [1]
    assert l1.finish_read(a, [reader]) == [L1Error.SUCCESS.value]
    assert [key.chunk_hash for key, _, _ in l1.evict_lru(1.0)] == [b"a" * 32]
    assert l1.memcheck()
