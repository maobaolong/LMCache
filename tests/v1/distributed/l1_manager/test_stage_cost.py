# SPDX-License-Identifier: Apache-2.0
# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error as E
from lmcache.v1.distributed.l1_manager.prototype_rust import (
    PrototypeRustL1Manager,
    _NativeManager,
)

pytest.importorskip("lmcache.v1.distributed._rust_core")


@pytest.fixture
def mgr():
    m = PrototypeRustL1Manager(
        L1MemoryManagerConfig(
            size_in_bytes=512, align_bytes=64, use_lazy=False, shm_name=""
        ),
        hash_len=1,
    )
    try:
        yield m
    finally:
        m.close()


A, B = [ObjectKey(bytes([x]), "test", 0) for x in (1, 2)]
L = MemoryLayoutDesc([torch.Size([64])], [torch.uint8])


def commit(m, keys):
    m.reserve_write(keys, [False] * len(keys), L)
    assert m.finish_write(keys) == dict.fromkeys(keys, E.SUCCESS)


def test_explicit_touch(mgr):
    commit(mgr, [A])
    commit(mgr, [B])
    mgr.reserve_read([A])
    mgr.finish_read([A])
    assert mgr.evict(1) == [A]
    commit(mgr, [A])
    mgr.touch_keys([B])
    assert mgr.evict(1) == [A]


def test_read_ttl(mgr):
    # Standard
    import time

    mgr.close()
    mgr = _NativeManager(L1ManagerConfig(mgr.config.memory_config, read_ttl_seconds=0))
    commit(mgr, [A])
    mgr.reserve_read([A])
    time.sleep(0.03)
    assert mgr.finish_read([A])[A] is E.KEY_IN_WRONG_STATE
    assert mgr.unsafe_read([A])[A][0] is E.KEY_NOT_READABLE
    assert not mgr.read_locked_views([A])
    mgr.close()


def test_targeted(mgr):
    commit(mgr, [A, B])
    mgr.reserve_read([A])
    assert mgr.delete([A, B]) == {A: E.KEY_IS_LOCKED, B: E.SUCCESS}
    assert mgr.delete([A], force=True) == {A: E.SUCCESS}
    assert mgr.memcheck()


def test_abort(mgr):
    commit(mgr, [B])
    mgr.reserve_write([A], [False], L)
    assert mgr.finish_write_and_delete([A, B]) == {A: E.SUCCESS, B: E.KEY_NOT_EXIST}
    assert mgr.get_staging_memory_usage() == 0
    assert mgr.memcheck()


def test_expired_writer(mgr):
    # Standard
    from time import sleep

    mgr.close()
    mgr = _NativeManager(L1ManagerConfig(mgr.config.memory_config, write_ttl_seconds=1))
    mgr.reserve_write([A], [False], L)
    sleep(1.05)
    assert mgr.finish_write([A]) == {A: E.KEY_IN_WRONG_STATE}
    assert mgr.finish_write_and_delete([A]) == {A: E.KEY_IN_WRONG_STATE}
    commit(mgr, [A])
    assert mgr.memcheck()
    mgr.close()


def test_tags(mgr):
    first = mgr.reserve_write([A], [False], L)[A][1]
    second = mgr.reserve_write([A], [False], L, tag="other")[A][1]
    first.raw_data.fill_(1)
    second.raw_data.fill_(2)
    assert mgr.reserve_write([A], [False], L, tag="other")[A][0] is E.KEY_NOT_WRITABLE
    assert mgr.finish_write([A], tag="other")[A] is E.SUCCESS
    assert mgr.finish_write([A])[A] is E.SUCCESS
    assert mgr.reserve_read([A])[A][1].raw_data[0].item() == 2
    assert mgr.memcheck()


def test_resident(mgr):
    commit(mgr, [A])
    old = mgr.reserve_read([A])[A][1]
    new = mgr.reserve_write([A], [False], L, allow_resident=True)[A][1]
    assert old.data_ptr != new.data_ptr
    assert mgr.finish_write([A])[A] is E.SUCCESS
    assert mgr.unsafe_read([A])[A][1].data_ptr == old.data_ptr


def test_temporary(mgr):
    mgr.reserve_write([A], [True], L)
    mgr.finish_write([A])
    mgr.reserve_read([A], 2)
    mgr.finish_read([A])
    assert mgr.unsafe_read([A])[A][0] is E.SUCCESS
    mgr.finish_read([A])
    assert mgr.unsafe_read([A])[A][0] is E.KEY_NOT_EXIST
    assert mgr.memcheck()


def test_fused(mgr):
    mgr.reserve_write([A], [True], L, tag="load")
    result = mgr.finish_write_and_reserve_read([A, B], 2, "load")
    assert result[B][0] is E.KEY_NOT_EXIST
    assert result[A][0] is E.SUCCESS
    mgr.finish_read([A])
    assert mgr.evict(1) == []
    mgr.finish_read([A])
    assert mgr.report_status()["total_object_count"] == 0


def test_prefetch(mgr):
    commit(mgr, [A])
    assert mgr.reserve_prefetch_hits([B, A], 2) == [1]
    assert mgr.get_prefetch_locked_bytes() == 64
    mgr.finish_read([A])
    assert mgr.get_prefetch_locked_bytes() == 64
    mgr.finish_read([A])
    assert mgr.get_prefetch_locked_bytes() == 0


def test_separate_results(mgr):
    commit(mgr, [A])
    first = mgr.reserve_read([A])
    second = mgr.unsafe_read([A])
    assert first[A][1] is not second[A][1]
    assert first[A] is not second[A]
    first.clear()
    assert second[A][0] is E.SUCCESS


def test_detached_read(mgr):
    commit(mgr, [A])
    locked = mgr.reserve_read([A])[A][1]
    locked.raw_data.fill_(55)
    detached = locked.raw_data.view(-1)
    raw = locked.byte_array
    del locked
    mgr.finish_read([A])
    mgr.delete([A])
    commit(mgr, [B])
    assert mgr.reserve_read([B])[B][1].data_ptr != detached.data_ptr()
    assert detached[0].item() == 55 and bytes(raw) == bytes([55]) * 64


def test_writer_lease(mgr):
    writer = mgr.reserve_write([A], [False], L)[A][1]
    writer.set_used_size(3)
    detached = writer.raw_data
    mgr.finish_write([A])
    with pytest.raises(RuntimeError):
        writer.set_used_size(2)
    assert mgr.reserve_read([A])[A][1].get_size() == 3
    mgr.delete([A], force=True)
    del writer
    other = mgr.reserve_write([B], [False], L)[B][1]
    assert other.data_ptr != detached.data_ptr()
    assert other.pin()
    mgr.finish_write_and_delete([B])
    other.unpin()
    assert mgr.report_status()["quarantined_bytes"] == 64
    assert mgr.memcheck()


def test_prefix_survives_and_packed_completion(mgr):
    commit(mgr, [A, B])
    assert mgr.evict(1) == [B]
    batch = mgr.batch_from_keys([A])
    deadline = mgr.new_native_read_deadline()
    assert mgr.lookup_native_prefix(batch, 0) == 1
    leases = mgr.read_native_batch(batch, float("inf"), deadline)
    assert leases is not None and len(leases) == 1
    mgr.finish_native_read(batch, float("inf"), deadline)
    assert mgr.evict(1) == [A]
    assert mgr.get_memory_usage()[0] == 64
    del leases
    assert mgr.get_memory_usage()[0] == 0


def test_queued_reject_stale_eviction(mgr):
    cfg = L1ManagerConfig(mgr.config.memory_config)
    cfg.eviction_implementation = "queued"
    queued = _NativeManager(cfg)
    try:
        commit(queued, [A])
        events = queued.poll_policy_events()
        cmd = events[-1][1]
        queued.touch_keys([A])
        queued.apply_eviction(cmd)
        assert queued.is_key_evictable(A)
        queued.apply_eviction(queued.poll_policy_events()[-1][1])
        assert queued.report_status()["total_object_count"] == 0
    finally:
        queued.close()


def test_packed_tag_lifetime(mgr):
    batch = mgr.batch_from_keys([A, B])
    writers = mgr.reserve_write_batch(batch, L, "load")
    first = writers[0]
    assert first is not None
    first.raw_data.fill_(7)
    assert (
        mgr.finish_write_batch(batch, writers, "load", True, None)
        == [E.SUCCESS.value] * 2
    )
    stale = mgr.finish_write_batch(batch, writers, "load", True, None)
    assert stale == [E.KEY_NOT_EXIST.value] * 2
    assert mgr.reserve_read([A])[A][1].raw_data[0].item() == 7


def test_eviction_identity_does_not_capture_request_data(mgr):
    keys = [
        ObjectKey(b"a", "model", 0, extra_attributes={"id": 1}),
        ObjectKey(b"a", "model", 0, 2, "s", tags={"tenant": "blue"}),
    ]
    commit(mgr, keys)
    evicted = mgr.evict(2)
    assert set(evicted) == set(keys)
    assert all(not key.extra_attributes for key in evicted)
    assert evicted[0].extra_attributes is not evicted[1].extra_attributes


def test_default_writer_migrates_before_partial_commit_and_competition(mgr):
    keys = [A, B]
    returned = mgr.reserve_write(keys, [False, False], L)
    assert mgr._pending is not None
    returned.clear()
    keys.reverse()
    assert mgr.finish_write([B])[B] is E.SUCCESS
    assert mgr._pending is None
    assert mgr.reserve_write([A], [False], L, "load")[A][0] is E.SUCCESS
    assert mgr.finish_write([A], "load")[A] is E.SUCCESS
    assert mgr.finish_write([A])[A] is E.SUCCESS
    assert mgr.get_staging_memory_usage() == 0
    assert mgr.memcheck()


def test_default_expansion_rejects_old_packed_completion(mgr):
    mgr.reserve_write([A], [False], L)
    batch = mgr.batch_from_keys([A])
    second = mgr.reserve_write_batch(batch, L, "load")
    assert mgr._pending is None
    assert mgr.finish_write_batch(batch, second, "load", True, None) == [
        E.SUCCESS.value
    ]
    assert mgr.finish_write([A])[A] is E.SUCCESS
    assert mgr.get_staging_memory_usage() == 0


def test_equal_context_across_encodings(mgr):
    key = ObjectKey(b"x", "m", 2, 9, "salt", tags={"a": "b", "c": "d"})
    commit(mgr, [key])
    alias = ObjectKey(b"x", "m", 2, 9, "salt", tags={"c": "d", "a": "b"})
    other = ObjectKey(b"x", "m", 2, 9, "salt", tags={"a": "b"})
    found = mgr.reserve_read([alias, other])
    assert found[alias][0] is E.SUCCESS
    assert found[other][0] is E.KEY_NOT_EXIST
    assert mgr.finish_read([key])[key] is E.SUCCESS
    assert mgr.evict(1) == [key]


def test_individual_lease_does_not_retain_other_slots(mgr):
    # First Party
    from lmcache.v1.memory_management import MemoryObj, TensorMemoryObj

    commit(mgr, [A, B])
    first = mgr.reserve_read([A, B])[A][1]
    second = mgr.unsafe_read([A])[A][1]
    assert isinstance(first, (MemoryObj, TensorMemoryObj))
    first.invalidate()
    assert not first.is_valid() and second.is_valid()
    assert first.get_l1_manager() == mgr.l1_manager_id
    mgr.finish_read([A, B])
    mgr.evict(2)
    assert mgr.get_memory_usage()[0] == 64
    del first
    assert mgr.get_memory_usage()[0] == 64
    mgr.close()
    assert second.get_size() == 64
    assert second.raw_tensor.numel() == 64


def test_hot_reads_keep_escaped_rows_and_objects_independent(mgr):
    commit(mgr, [A, B])
    for _ in range(3):
        mgr.reserve_read([A, B])
        mgr.finish_read([A, B])
    result = mgr.reserve_read([A, B])
    old_row = result.pop(A)
    old_view = result.pop(B)[1]
    following = mgr.unsafe_read([A, B])
    assert following[A] is not old_row
    assert following[B][1] is not old_view
    old_view.invalidate()
    assert following[B][1].is_valid()
    mgr.finish_read([A, B]).clear()
    assert mgr.unsafe_read([A, B])[A][0] is E.KEY_NOT_READABLE
    alias = ObjectKey(identity=A.identity, extra_attributes={"caller": "other"})
    assert next(iter(mgr.reserve_read([alias, B]))) is alias
    assert mgr.finish_read([alias, B]) == {A: E.SUCCESS, B: E.SUCCESS}
    del following, old_row, old_view
    assert len(mgr.evict(2)) == 2
    assert mgr.get_memory_usage()[0] == 0


def test_hot_temporary_release_drops_all_internal_leases(mgr):
    mgr.reserve_write([A], [True], L)
    mgr.finish_write([A])
    for _ in range(4):
        mgr.reserve_read([A])
    mgr.finish_read([A], 4)
    assert mgr.get_memory_usage()[0] == 0
    commit(mgr, [A])
    assert mgr.unsafe_read([A])[A][0] is E.KEY_NOT_READABLE


@pytest.mark.parametrize("width", [7, 32, 65])
def test_width_and_rank_do_not_change_key_equality(width):
    m = PrototypeRustL1Manager(
        L1MemoryManagerConfig(
            size_in_bytes=512, align_bytes=64, use_lazy=False, shm_name=""
        ),
        hash_len=width,
    )
    try:
        keys = [ObjectKey(b"a" * width, "model", rank) for rank in (0, 1 << 99)]
        commit(m, keys)
        for key in keys:
            assert m.reserve_read([key])[key][0] is E.SUCCESS
            assert m.finish_read([key])[key] is E.SUCCESS
        assert set(m.evict(2)) == set(keys)
    finally:
        m.close()


def test_named_writer_survives_default_abort(mgr):
    mgr.reserve_write([A], [False], L, "background")
    mgr.reserve_write([A], [False], L)
    assert mgr.finish_write_and_delete([A])[A] is E.SUCCESS
    assert mgr.get_staging_memory_usage() == 64
    assert mgr.delete([A])[A] is E.KEY_IS_LOCKED
    assert mgr.finish_write([A], "background")[A] is E.SUCCESS
    assert mgr.memcheck()


def test_partial_default_batch_keeps_only_successful_grants(mgr):
    commit(mgr, [A])
    rows = mgr.reserve_write([A, B], [False, False], L)
    assert rows[A][0] is E.KEY_NOT_WRITABLE
    assert rows[B][0] is E.SUCCESS
    rows[B][1].set_used_size(5)
    rows.clear()
    assert mgr.finish_write([A, B]) == {A: E.KEY_NOT_EXIST, B: E.SUCCESS}
    assert mgr.reserve_read([B])[B][1].get_size() == 5
    assert mgr.get_staging_memory_usage() == 0


def test_release_public_preserves_position_and_temporary_events(mgr):
    mgr.reserve_write([A, B], [True, False], L)
    mgr.finish_write([A, B])
    mgr.reserve_read([A, A, B])
    assert mgr.finish_read([A, B, A]) == {A: E.SUCCESS, B: E.SUCCESS}
    assert mgr.finish_read([A, B]) == {A: E.KEY_NOT_EXIST, B: E.KEY_IN_WRONG_STATE}
    assert mgr.evict(2) == [B]
    assert mgr.memcheck()


def test_policy_never_owns_request_metadata(mgr):
    # Standard
    import weakref

    class Token:
        pass

    token = Token()
    ref = weakref.ref(token)
    key = ObjectKey(b"c", "m", 0, extra_attributes={"value": token})
    commit(mgr, [key])
    del key, token
    assert ref() is None
    victim = mgr.evict(1)[0]
    assert victim == ObjectKey(b"c", "m", 0)
    assert not victim.extra_attributes


def test_escaped_tuple_or_view_alone_blocks_recycling(mgr):
    commit(mgr, [A])
    for _ in range(3):
        mgr.reserve_read([A])
        mgr.finish_read([A])
    escaped = mgr.reserve_read([A])[A][1]
    view = mgr.unsafe_read([A])[A][1]
    assert view is not escaped
    del escaped, view
    pair = mgr.unsafe_read([A])[A]
    assert mgr.unsafe_read([A])[A] is not pair
    del pair
    mgr.unsafe_read([A])[A][1].invalidate()
    assert mgr.unsafe_read([A])[A][1].is_valid()
    mgr.finish_read([A])
    mgr.delete([A])
    assert mgr.get_memory_usage()[0] == 0


def test_reused_frame_still_checks_each_read_deadline(mgr):
    commit(mgr, [A, B])
    for _ in range(3):
        mgr.reserve_read([A, B])
        mgr.finish_read([A, B])
    mgr.reserve_read([A])
    out = mgr.unsafe_read([A, B])
    assert out[A][0] is E.SUCCESS and out[B][0] is E.KEY_NOT_READABLE
    assert mgr.finish_read([A])[A] is E.SUCCESS
    assert mgr.finish_read([A])[A] is E.KEY_IN_WRONG_STATE
    mgr.reserve_read([A, B])
    mgr.finish_read([A, B])
    mgr.delete([B])
    assert mgr.reserve_read([A, B])[B][0] is E.KEY_NOT_EXIST
    assert mgr.finish_read([A])[A] is E.SUCCESS
    assert mgr.is_key_evictable(A)


def test_competing_writer_preserves_published_read_state(mgr):
    mgr.reserve_write([A], [False], L, tag="second")
    mgr.reserve_write([A], [False], L, tag="first")
    mgr.finish_write([A], tag="first")
    buf = mgr.reserve_read([A])[A][1]
    assert mgr.finish_write([A], tag="second")[A] is E.SUCCESS
    assert mgr.unsafe_read([A])[A][1].data_ptr == buf.data_ptr
    assert mgr.evict(1) == []
    assert mgr.finish_read([A])[A] is E.SUCCESS
    assert mgr.evict(1) == [A]


def test_lru_skips_locked_head_and_recycles_unlinked_positions(mgr):
    commit(mgr, [A])
    commit(mgr, [B])
    mgr.reserve_read([A])
    assert mgr.evict(0) == []
    assert mgr.evict(10) == [B]
    commit(mgr, [B])
    mgr.finish_read([A])
    assert mgr.evict(10) == [A, B]
    assert mgr.evict(1) == []


def test_mixed_context_width_checked_after_early_fallback(mgr):
    with pytest.raises(ValueError, match="1-byte"):
        mgr.batch_from_keys([A, ObjectKey(b"b", "other", 1), ObjectKey(b"ab", "m", 1)])
    assert mgr.report_status()["total_object_count"] == 0


def test_ratio_evict_unobserved_invalidates_private_frames(mgr):
    mgr.close()
    m = _NativeManager(L1ManagerConfig(mgr.config.memory_config))
    try:
        commit(m, [A])
        for _ in range(4):
            m.reserve_read([A])
            m.finish_read([A])
        assert m.evict_lru(1.0) is None
        assert m.get_memory_usage()[0] == 0
        assert m.reserve_read([A])[A][0] is E.KEY_NOT_EXIST
    finally:
        m.close()


def test_view_with_user_cycle_releases_allocation(mgr):
    # Standard
    import gc

    commit(mgr, [A])
    view = mgr.reserve_read([A])[A][1]
    view.user_data = view
    mgr.finish_read([A])
    mgr.delete([A])
    assert mgr.get_memory_usage()[0] == 64
    del view
    gc.collect()
    assert mgr.get_memory_usage()[0] == 0


def test_read_slots_cannot_follow_replacement_or_cross_managers(mgr):
    commit(mgr, [A, B])
    batch = mgr.batch_from_keys([A, B])
    mgr.reserve_read([A, B])
    mgr.finish_read([A, B])
    mgr.delete([A])
    assert mgr.reserve_read([A, B])[A][0] is E.KEY_NOT_EXIST
    mgr.finish_read([B])
    commit(mgr, [A])
    assert mgr.reserve_read([A, B])[A][0] is E.SUCCESS
    assert mgr.finish_read([A, B]) == {A: E.SUCCESS, B: E.SUCCESS}
    other = _NativeManager(L1ManagerConfig(mgr.config.memory_config))
    try:
        commit(other, [B])
        assert other._core.reserve_read(batch)[0][0] == E.KEY_NOT_EXIST.value
        assert other.finish_read([B])[B] is E.SUCCESS
        assert other._core.reserve_read(batch[::-1])[0][0] == E.SUCCESS.value
        other.finish_read([B])
    finally:
        other.close()


def test_recency_hint_rechecks_recycled_positions(mgr):
    commit(mgr, [A])
    commit(mgr, [B])
    for _ in range(3):
        mgr.touch_keys([A])
    assert mgr.evict(1) == [B]
    commit(mgr, [B])
    mgr.touch_keys([A])
    assert mgr.evict(1) == [B]
    mgr.delete([A])
    commit(mgr, [B])
    other = ObjectKey(b"x", "m", 1)
    commit(mgr, [other])
    mgr.touch_keys([A])
    assert mgr.evict(1) == [B]


def test_first_release_ignores_caller_edits_and_keeps_no_read_views(mgr):
    commit(mgr, [A, B])
    keys = [A, B]
    result = mgr.reserve_read(keys)
    result.clear()
    assert mgr.finish_read(keys) == {A: E.SUCCESS, B: E.SUCCESS}
    assert mgr.finish_read(keys) == {A: E.KEY_IN_WRONG_STATE, B: E.KEY_IN_WRONG_STATE}
    assert not mgr._reads
    mgr.evict(2)
    assert mgr.get_memory_usage()[0] == 0


def test_full_writer_refresh_after_intervening_touch(mgr):
    c = ObjectKey(b"c", "test", 0)
    commit(mgr, [c])
    mgr.reserve_write([A, B], [False, False], L)
    mgr.touch_keys([c])
    assert mgr.finish_write([A, B]) == {A: E.SUCCESS, B: E.SUCCESS}
    assert mgr.evict(3) == [c, B, A]
    commit(mgr, [A, B])
    assert mgr.evict(2) == [B, A]


def test_all_resident_rejection_preserves_error_codes_and_duplicates(mgr):
    commit(mgr, [A, B])
    keys = [B, A, B]
    rows = mgr.reserve_write(keys, [False] * 3, L)
    assert list(rows) == [B, A]
    assert rows == dict.fromkeys(keys, (E.KEY_NOT_WRITABLE, None))
    rows.clear()
    assert mgr.finish_write(keys) == dict.fromkeys(keys, E.KEY_NOT_EXIST)
    assert mgr.evict(2) == [B, A]


def test_first_read_keeps_retained_leases_private_and_honors_release(mgr):
    commit(mgr, [A, B])
    result = mgr.reserve_read([A, B])
    first = result[A][1]
    del result
    again = mgr.unsafe_read([A, B])
    assert again[A][1] is not first
    first.invalidate()
    assert again[A][1].is_valid()
    del again, first
    mgr.finish_read([A, B])
    assert mgr.unsafe_read([A, B])[A][0] is E.KEY_NOT_READABLE
    mgr.evict(2)
    assert mgr.get_memory_usage()[0] == 0


def test_first_recency_hint_cannot_touch_a_replacement(mgr):
    other = ObjectKey(b"x", "test", 0)
    commit(mgr, [A])
    commit(mgr, [B])
    mgr.reserve_read([A])
    mgr.finish_read([A])
    assert mgr.delete([A])[A] is E.SUCCESS
    commit(mgr, [other])
    mgr.touch_keys([B])
    mgr.touch_keys([A])
    assert mgr.evict(2) == [other, B]


def test_duplicate_write_keeps_only_live_complete_grants(mgr):
    keys = [A, B]
    flags = [False, False]
    mgr.reserve_write(keys, flags, L)
    pending = mgr._pending
    assert pending is not None
    result = mgr.reserve_write(keys.copy(), flags, L)
    assert result == dict.fromkeys(keys, (E.KEY_NOT_WRITABLE, None))
    assert mgr._pending is pending
    assert mgr.finish_write(keys) == dict.fromkeys(keys, E.SUCCESS)
    assert mgr.memcheck()


def test_duplicate_write_replaces_expired_generation(mgr):
    mgr.close()
    m = _NativeManager(L1ManagerConfig(mgr.config.memory_config, write_ttl_seconds=0))
    try:
        first = m.reserve_write([A], [False], L)[A][1]
        second = m.reserve_write([A], [False], L)[A][1]
        assert first is not None and second is not None and first is not second
        assert not first.handle.writer_is_active()
        assert m.finish_write([A])[A] is E.KEY_IN_WRONG_STATE
    finally:
        m.close()


def test_default_batch_late_mismatch_keeps_other_grants(mgr):
    batch = mgr.batch_from_keys([A, B])
    grants = mgr.reserve_write_batch(batch, L, "")
    first, second = grants.handles
    assert first is not None and second is not None
    # The first entry matches. The second belongs to the wrong key.
    assert mgr._core.finish_write(batch, [first, first], "") == [
        E.SUCCESS.value,
        E.KEY_IN_WRONG_STATE.value,
    ]
    assert not first.writer_is_active() and second.writer_is_active()
    assert mgr.get_staging_memory_usage() == 64
    assert mgr.finish_write_batch(batch, grants, "", True, None) == [
        E.KEY_NOT_EXIST.value,
        E.SUCCESS.value,
    ]
    assert mgr.get_staging_memory_usage() == 0
    assert mgr.memcheck()


def test_default_batch_preserves_reordered_completion_and_lru(mgr):
    mgr.reserve_write([A, B], [False, False], L)
    assert mgr.finish_write([B, A]) == {B: E.SUCCESS, A: E.SUCCESS}
    assert mgr.evict(2) == [A, B]


def test_read_frame_requires_unique_successful_rows(mgr):
    commit(mgr, [A])
    alias = ObjectKey(identity=A.identity)
    keys = [A, alias]
    held = mgr.reserve_read(keys)
    assert list(held) == [A]
    assert next(iter(held)) is A
    assert mgr.unsafe_read(keys)[A][1] is not held[A][1]
    assert mgr.finish_read(keys)[A] is E.SUCCESS
    partial = mgr.reserve_read([A, B])
    assert partial[B][0] is E.KEY_NOT_EXIST
    assert mgr.unsafe_read([A, B])[B][0] is E.KEY_NOT_EXIST
    assert mgr.finish_read([A])[A] is E.SUCCESS


def test_discarded_read_views_balance_type_references(mgr):
    # Standard
    import gc
    import sys
    import sysconfig

    if sys.implementation.name != "cpython" or sysconfig.get_config_var(
        "Py_GIL_DISABLED"
    ):
        pytest.skip("requires CPython with GIL")
    commit(mgr, [A])
    lease_type = type(mgr.reserve_read([A])[A][1])
    mgr.finish_read([A])
    gc.collect()
    before = sys.getrefcount(lease_type)
    for _ in range(64):
        row = mgr.reserve_read([A])[A]
        assert gc.is_tracked(row[1])
        mgr.finish_read([A])
        del row
    gc.collect()
    assert sys.getrefcount(lease_type) <= before + 2
