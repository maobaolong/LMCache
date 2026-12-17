# SPDX-License-Identifier: Apache-2.0
"""Public manager semantics and the lifetime of exported storage."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event
from weakref import ref
import gc
import sys
import time
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.eviction import L1EvictionPolicy
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.distributed.l1_manager.rust_dram import RustDramL1Manager
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of

_LAYOUT = MemoryLayoutDesc([torch.Size([8])], [torch.uint8])


def _config(blocks: int = 1) -> L1ManagerConfig:
    return L1ManagerConfig(
        L1MemoryManagerConfig(blocks * 4096, use_lazy=False, shm_name="")
    )


@pytest.fixture
def l1(request: pytest.FixtureRequest) -> Iterator[RustDramL1Manager]:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    manager = RustDramL1Manager(_config(getattr(request, "param", 1)))
    try:
        yield manager
    finally:
        manager.close()


def test_missing_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "lmcache.v1.distributed._rust_core", None)
    with pytest.raises(RuntimeError, match="LMCACHE_BUILD_RUST_CORE=1"):
        RustDramL1Manager(_config())


@pytest.mark.parametrize("option", ["use_lazy", "shm_name", "mlock", "use_hugepages"])
def test_unsupported_pool_options(option: str) -> None:
    config = _config()
    setattr(config.memory_config, option, "pool" if option == "shm_name" else True)
    with pytest.raises(ValueError, match="private"):
        RustDramL1Manager(config)


@pytest.mark.parametrize("l1", [3], indirect=True)
def test_eviction_keeps_prefix_and_skips_locked_keys(l1: RustDramL1Manager) -> None:
    policy = LRUEvictionPolicy()
    l1.register_listener(L1EvictionPolicy(policy))
    keys = [ObjectKey(bytes([i]), "m", 0) for i in range(3)]
    l1.reserve_write(keys, [False] * 3, _LAYOUT)
    l1.finish_write(keys)
    l1.reserve_read(keys[2:])
    (action,) = policy.get_eviction_actions(1.0, l1.is_key_evictable)
    assert action.keys == [keys[1], keys[0]]
    l1.finish_read(keys[2:])
    (action,) = policy.get_eviction_actions(0.34, l1.is_key_evictable)
    assert action.keys == keys[2:]
    l1.clear()
    assert policy.get_num_tracked_keys() == 0


def test_read_reservations_have_independent_pins(l1: RustDramL1Manager) -> None:
    key = ObjectKey(b"chunk", "model", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    first = l1.reserve_read([key])[key][1]
    second = l1.reserve_read([key])[key][1]
    assert first is not None and second is not None
    assert first is not second and first.data_ptr == second.data_ptr
    assert first.pin() and not second.is_pinned
    assert first.unpin()
    l1.finish_read([key], 2)


def test_rust_prefetch_preserves_key_isolation(l1: RustDramL1Manager) -> None:
    tags = {"lmcache.tag.test": "a"}
    first = ObjectKey(b"one", "model", 0, cache_salt="scope", tags=tags)
    isolated = ObjectKey(b"one", "model", 0, cache_salt="other", tags=tags)
    tagged = ObjectKey(
        b"one", "model", 0, cache_salt="scope", tags={"lmcache.tag.test": "b"}
    )
    assert l1.reserve_write([first], [False], _LAYOUT)[first][0] == L1Error.SUCCESS
    assert l1.finish_write([first]) == {first: L1Error.SUCCESS}
    results = l1.reserve_read([isolated, first, tagged])
    assert [err for err, _ in results.values()] == [
        L1Error.KEY_NOT_EXIST,
        L1Error.SUCCESS,
        L1Error.KEY_NOT_EXIST,
    ]
    l1.track_prefetch_locked([first])
    assert l1.get_prefetch_locked_bytes() == 8
    assert l1.finish_read([first]) == {first: L1Error.SUCCESS}
    assert l1.get_prefetch_locked_bytes() == 0


@pytest.mark.cuda
@pytest.mark.skipif(
    torch_device_type != "cuda" or not torch_dev.is_available(),
    reason="requires CUDA DMA",
)
def test_rust_read_view_retains_block_during_async_cuda_copy(
    l1: RustDramL1Manager,
) -> None:
    cupy = pytest.importorskip("cupy")
    key = ObjectKey(b"cuda-copy", "model", 0)
    replacement = ObjectKey(b"other", "model", 0)
    error, writer = l1.reserve_write([key], [True], _LAYOUT)[key]
    assert error == L1Error.SUCCESS and writer is not None
    raw = writer.raw_tensor
    assert raw is not None and raw.is_pinned()
    source = torch.arange(8, dtype=torch.uint8, device=torch_device_type)
    target = torch.empty_like(source)
    raw[:8].copy_(source, non_blocking=True)
    torch_dev.current_stream().synchronize()
    del writer, raw
    assert l1.finish_write([key])[key] == L1Error.SUCCESS

    error, obj = l1.reserve_read([key])[key]
    assert error == L1Error.SUCCESS and obj is not None
    assert obj.raw_tensor is not None
    view = obj.raw_tensor[:8]
    assert view.is_pinned()
    del obj

    # A host callback keeps the stream pending until the L1 lock is gone.
    stream = cupy.cuda.Stream(non_blocking=True)
    torch_stream = torch_dev.ExternalStream(stream.ptr)
    completion = torch_dev.Event()
    resume = Event()
    stream.launch_host_func(lambda gate: gate.wait(timeout=10), resume)
    try:
        with torch_dev.stream(torch_stream):
            target.copy_(view, non_blocking=True)
            completion.record()
        assert l1.finish_read([key])[key] == L1Error.SUCCESS
        assert l1.unsafe_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        assert not completion.query()
        assert l1.reserve_write([replacement], [False], _LAYOUT)[replacement] == (
            L1Error.OUT_OF_MEMORY,
            None,
        )
    finally:
        resume.set()
        stream.synchronize()

    assert completion.query()
    assert torch.equal(source, target)
    del view
    assert (
        l1.reserve_write([replacement], [False], _LAYOUT)[replacement][0]
        == L1Error.SUCCESS
    )


def test_rust_retained_views_prevent_reuse_and_survive_pool_close(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"one", "model", 0)
    next_key = ObjectKey(b"two", "model", 0)
    try:
        error, writer = l1.reserve_write([key], [True], _LAYOUT, "prefetch")[key]
        assert error == L1Error.SUCCESS and writer is not None
        raw = writer.raw_tensor
        assert raw is not None
        raw.fill_(42)
        writer.set_used_size(4)
        del writer, raw
        error, obj = l1.finish_write_and_reserve_read([key], 2, "prefetch")[key]
        assert error == L1Error.SUCCESS and obj is not None
        assert obj.get_l1_manager() == l1.l1_manager_id
        assert obj.get_size() == 4 and obj.get_physical_size() == 4096
        assert obj.pin() and obj.is_pinned
        assert obj.unpin() and not obj.is_pinned
        assert obj.tensor is not None and obj.tensor.tolist() == [42] * 4
        buf = obj.byte_array
        tensor = obj.raw_tensor
        assert len(buf) == 4 and tensor is not None
        del obj
        assert l1.finish_read([key])[key] == L1Error.SUCCESS
        assert l1.unsafe_read([key])[key][0] == L1Error.SUCCESS
        assert l1.finish_read([key])[key] == L1Error.SUCCESS
        assert l1.unsafe_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        assert (
            l1.reserve_write([next_key], [False], _LAYOUT)[next_key][0]
            == L1Error.OUT_OF_MEMORY
        )
        del tensor
        assert (
            l1.reserve_write([next_key], [False], _LAYOUT)[next_key][0]
            == L1Error.OUT_OF_MEMORY
        )
    finally:
        l1.close()
    assert bytes(buf) == bytes([42]) * 4
    del buf
    assert l1.get_memory_usage()[0] == 0


def test_rust_deferred_view_keeps_its_block_after_close(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"held", "model", 0)
    try:
        error, obj = l1.reserve_write([key], [False], _LAYOUT)[key]
        assert error == L1Error.SUCCESS and obj is not None
        assert obj.raw_tensor is not None
        obj.raw_tensor.fill_(19)
        del obj
        assert l1.finish_write([key]) == {key: L1Error.SUCCESS}
        assert l1.reserve_read([key])[key][0] is L1Error.SUCCESS
        views = [l1.unsafe_read([key])[key][1]]
        assert l1.finish_read([key]) == {key: L1Error.SUCCESS}
    finally:
        l1.close()
    assert l1.get_memory_usage()[0] == 4096
    (obj,) = views
    assert obj is not None
    raw = obj.raw_tensor
    assert raw is not None
    derived = raw[1:4]
    del views, obj, raw
    assert derived.tolist() == [19, 19, 19]
    assert l1.get_memory_usage()[0] == 4096
    del derived
    assert l1.get_memory_usage()[0] == 0


def test_rust_abort_quarantines_a_pinned_writer(l1: RustDramL1Manager) -> None:
    key = ObjectKey(b"aborted", "model", 0)
    _, writer = l1.reserve_write([key], [False], _LAYOUT)[key]
    assert writer is not None
    writer.pin()
    del writer
    assert l1.finish_write_and_delete([key])[key] == L1Error.SUCCESS
    assert l1.report_status()["quarantined_bytes"] == 8
    assert l1.reserve_write([key], [False], _LAYOUT)[key][0] == L1Error.OUT_OF_MEMORY


def test_expiry_allows_eviction_and_write_retry() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    config = _config(2)
    config.read_ttl_seconds = config.write_ttl_seconds = 1
    l1 = RustDramL1Manager(config)
    key = ObjectKey(b"retry", "model", 0)
    reader = ObjectKey(b"reader", "model", 0)
    try:
        assert (
            l1.reserve_write([reader], [False], _LAYOUT)[reader][0] == L1Error.SUCCESS
        )
        assert l1.finish_write_and_reserve_read([reader])[reader][0] == L1Error.SUCCESS
        assert l1.reserve_write([key], [False], _LAYOUT)[key][0] == L1Error.SUCCESS
        assert not l1.is_key_evictable(reader)
        deadline = time.monotonic() + 3
        while not l1.is_key_evictable(key) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert l1.is_key_evictable(key)
        assert l1.is_key_evictable(reader)
        assert l1.unsafe_read([reader])[reader][0] == L1Error.KEY_NOT_READABLE
        assert l1.reserve_write([key], [False], _LAYOUT)[key][0] == L1Error.SUCCESS
    finally:
        l1.close()


def test_writer_defers_views_and_keeps_lease_after_close(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = ObjectKey(b"lazy", "model", 0)
    with monkeypatch.context() as probe:

        def unexpected_tensor(*args: object, **kwargs: object) -> None:
            pytest.fail("pointer-only writes must not construct a tensor")

        probe.setattr(torch, "frombuffer", unexpected_tensor)
        _, writer = l1.reserve_write([key], [False], _LAYOUT)[key]
        assert writer is not None and writer.shm_offset == 0
        assert writer.data_ptr and "meta" not in vars(writer)
        writer.set_used_size(3)
        assert writer.shm_byte_length == 3
        writer.byte_array.cast("B")[:] = b"abc"
        assert l1.finish_write([key]) == {key: L1Error.SUCCESS}
        l1.close()
    tensor = writer.raw_tensor
    assert tensor is not None
    del writer
    assert tensor[:3].tolist() == [97, 98, 99]
    assert l1.get_memory_usage()[0] == 4096
    del tensor
    assert l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("l1", [5], indirect=True)
def test_interleaved_tags_and_conflicting_publication(l1: RustDramL1Manager) -> None:
    a, b, c = (ObjectKey(chunk, "model", 0) for chunk in (b"a", b"b", b"c"))
    first = l1.reserve_write([a, b], [False, False], _LAYOUT, "first")
    second = l1.reserve_write([a, c], [False, False], _LAYOUT, "second")
    winner = first[a][1]
    loser = second[a][1]
    assert winner is not None and loser is not None
    assert loser.pin()
    assert l1.finish_write([b, b], "first") == {b: L1Error.SUCCESS}
    assert l1.finish_write([a], "first") == {a: L1Error.SUCCESS}
    assert l1.finish_write([a, c], "second") == dict.fromkeys([a, c], L1Error.SUCCESS)
    assert l1.get_quarantined_memory_usage() == 8
    read = l1.reserve_read([a])[a][1]
    assert read is not None and read.data_ptr == winner.data_ptr
    assert loser.unpin()
    assert l1.finish_read([a]) == {a: L1Error.SUCCESS}
    assert l1.get_staging_memory_usage() == 0


@pytest.mark.parametrize("l1", [3], indirect=True)
def test_publication_listener_gets_current_keys_and_skips_temporary(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    listener = L1EvictionPolicy(LRUEvictionPolicy())
    seen: list[ObjectKey] = []
    monkeypatch.setattr(listener, "on_l1_keys_write_finished", seen.extend)
    l1.register_listener(listener)
    keys = [ObjectKey(bytes([n]), "model", 0) for n in range(3)]
    assert len(l1.reserve_write(keys, [False, True, False], _LAYOUT, "a")) == 3
    current = [
        ObjectKey(identity=k.identity, extra_attributes={"new": True})
        for k in reversed(keys)
    ]
    results = l1.finish_write([*current, current[0]], "a")
    assert list(results) == current and all(
        v == L1Error.SUCCESS for v in results.values()
    )
    assert all(a is b for a, b in zip(results, current, strict=True))
    assert len(seen) == 2 and seen[0] is current[0] and seen[1] is current[2]
    assert l1.get_staging_memory_usage() == 0


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_rejected_writers_do_not_consume_prior_grants(l1: RustDramL1Manager) -> None:
    a, b = [ObjectKey(k, "m", 0) for k in (b"a", b"b")]
    first = l1.reserve_write([a, b], [False, True], _LAYOUT)
    assert all(obj is not None for _, obj in first.values())
    busy = l1.reserve_write([b, a, b], [False] * 3, _LAYOUT)
    assert list(busy) == [b, a]
    assert all(value == (L1Error.KEY_NOT_WRITABLE, None) for value in busy.values())
    assert l1.finish_write([a, b]) == dict.fromkeys([a, b], L1Error.SUCCESS)


@pytest.mark.parametrize("l1", [4], indirect=True)
def test_resident_rejection_allows_explicit_and_partial_writes(
    l1: RustDramL1Manager,
) -> None:
    a, b, c = [ObjectKey(k, "m", 0) for k in (b"a", b"b", b"c")]
    l1.reserve_write([a, b], [False] * 2, _LAYOUT)
    assert l1.finish_write([a, b]) == dict.fromkeys([a, b], L1Error.SUCCESS)
    blocked = l1.reserve_write([b, a], [False] * 2, _LAYOUT)
    assert list(blocked.values()) == [(L1Error.KEY_NOT_WRITABLE, None)] * 2
    mixed = l1.reserve_write([b, c], [False] * 2, _LAYOUT)
    assert mixed[b] == (L1Error.KEY_NOT_WRITABLE, None)
    assert mixed[c][0] is L1Error.SUCCESS
    retry = l1.reserve_write([a], [False], _LAYOUT, allow_resident=True)
    assert retry[a][0] is L1Error.SUCCESS
    assert l1.finish_write([a, c]) == dict.fromkeys([a, c], L1Error.SUCCESS)


@pytest.mark.parametrize("l1", [3], indirect=True)
def test_release_rechecks_order_aliases_and_mixed_status(
    l1: RustDramL1Manager,
) -> None:
    """A partial or changed request must release only the supplied identities."""
    a, b, c = keys = [ObjectKey(k, "m", 0) for k in (b"a", b"b", b"c")]
    l1.reserve_write(keys, [False] * 3, _LAYOUT)
    l1.finish_write(keys)
    l1.reserve_read(keys)
    alias = ObjectKey(identity=b.identity, extra_attributes={"changed": True})
    released = l1.finish_read([a, alias, c])
    assert list(released)[1] is alias
    assert list(released.values()) == [L1Error.SUCCESS] * 3
    l1.reserve_read(keys)
    missing = ObjectKey(b"absent", "m", 0)
    assert l1.finish_read([a, c, missing]) == {
        a: L1Error.SUCCESS,
        c: L1Error.SUCCESS,
        missing: L1Error.KEY_NOT_EXIST,
    }
    assert l1.unsafe_read([b])[b][0] is L1Error.SUCCESS
    assert l1.finish_read([b]) == {b: L1Error.SUCCESS}
    assert all(l1.is_key_evictable(k) for k in keys)


@pytest.mark.parametrize("l1", [3], indirect=True)
def test_interleaved_writers_keep_other_grants_on_the_same_tag(
    l1: RustDramL1Manager,
) -> None:
    a, b, c = (ObjectKey(name, "model", 0) for name in (b"a", b"b", b"c"))
    first = l1.reserve_write([a, b], [False, False], _LAYOUT, tag="tag")
    second = l1.reserve_write([c], [False], _LAYOUT, tag="tag")
    writer = second[c][1]
    assert first[a][1] is not None and first[b][1] is not None
    assert writer is not None
    alias = ObjectKey(b"a", "model", 0, extra_attributes={"alias": True})
    result = l1.finish_write([b, alias, a], tag="tag")
    assert list(result) == [b, a] and list(result)[1] is alias
    assert list(result.values()) == [L1Error.SUCCESS, L1Error.SUCCESS]
    assert l1.get_staging_memory_usage() == 8
    assert l1.finish_write([c], tag="tag") == {c: L1Error.SUCCESS}
    assert l1.get_staging_memory_usage() == 0
    _, saved = l1.reserve_read([c])[c]
    assert saved is not None and saved.data_ptr == writer.data_ptr
    l1.finish_read([c])


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_storage_manager_uses_existing_read_path(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inject only at construction. Exercise real prefetch and owner dispatch."""
    config = StorageManagerConfig(
        l1_manager_config=l1.config, eviction_config=EvictionConfig("noop")
    )
    with monkeypatch.context() as factory:
        factory.setattr(
            "lmcache.v1.distributed.storage_manager.create_l1_managers",
            lambda configs: [l1],
        )
        storage = StorageManager(config)
    try:
        keys = [ObjectKey(b"hash", "m", i, object_group_id=i) for i in range(2)]
        reservations = storage.reserve_write(keys, _LAYOUT)
        for index, key in enumerate(keys):
            tensor = reservations[key].raw_tensor
            assert tensor is not None
            tensor.fill_(index + 7)
        owners = l1_owners_of(reservations)
        storage.finish_write(keys, owners)
        task = storage.submit_prefetch_task(
            PrefetchTaskSpec(
                key_groups=[
                    GroupedObjectKeys([key], i, _LAYOUT, num_kv_readers=2)
                    for i, key in enumerate(keys)
                ],
                allowed_l2_memory_tags=frozenset(),
            )
        )
        result = storage.query_prefetch_status(task)
        assert result is not None and result.l1_hit_count == 2
        assert result.l1_owners == owners and l1.get_prefetch_locked_bytes() == 16

        def unexpected_rows(keys: list[ObjectKey]) -> None:
            pytest.fail("a single-owner full hit built per-key result rows")

        monkeypatch.setattr(l1, "unsafe_read", unexpected_rows)
        with storage.read_prefetched_results(keys, owners) as objects:
            assert objects is not None
            assert [bytes(obj.byte_array) for obj in objects] == [
                bytes([7]) * 8,
                bytes([8]) * 8,
            ]
        assert l1.read_locked_views([*keys, ObjectKey(b"missing", "m", 0)]) is None
        storage.finish_read_prefetched(keys, read_locks=2, l1_owners=owners)
        assert l1.read_locked_views(keys) is None
        assert l1.get_prefetch_locked_bytes() == 0
        assert all(l1.is_key_evictable(key) for key in keys)
    finally:
        storage.close()


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_force_clear_does_not_reuse_escaped_writer_or_read_view(
    l1: RustDramL1Manager,
) -> None:
    first, second = keys = [ObjectKey(name, "m", 0) for name in (b"a", b"b")]
    desc = l1.get_l1_memory_desc()
    assert desc is not None and desc.size == desc.stable_registration_size == 8192
    writers = l1.reserve_write(keys, [False, False], _LAYOUT)
    writer = writers[second][1]
    assert writer is not None and desc.ptr <= writer.data_ptr < desc.ptr + desc.size
    del writers
    l1.finish_write([first])
    read = l1.reserve_read([first])[first][1]
    assert read is not None
    l1.clear()
    assert l1.get_staging_memory_usage() == 8 and l1.get_memory_usage()[0] == 8192
    l1.clear(force=True)
    assert l1.get_staging_memory_usage() == 0 and l1.get_memory_usage()[0] == 8192
    with pytest.raises(RuntimeError, match="reservation"):
        writer.set_used_size(3)
    assert l1.finish_read([first])[first] is L1Error.KEY_NOT_EXIST
    del read
    assert l1.get_memory_usage()[0] == 4096
    del writer
    assert l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("l1", [4], indirect=True)
def test_concurrent_batches_retire_only_their_own_snapshot(
    l1: RustDramL1Manager,
) -> None:
    a, b, c, d = [ObjectKey(bytes([n]), "m", 0) for n in range(4)]
    for keys in ([a, b], [c, d]):
        l1.reserve_write(keys, [False, False], _LAYOUT)
    assert len(l1._pending) == 2
    assert l1.finish_write([c, d]) == dict.fromkeys([c, d], L1Error.SUCCESS)
    assert list(l1._pending) == [id(a)]
    assert l1.finish_write_and_delete([b]) == {b: L1Error.SUCCESS}
    assert not l1._pending
    assert l1.finish_write([a]) == {a: L1Error.SUCCESS}
    assert l1.get_staging_memory_usage() == 0
    assert l1.get_memory_usage()[0] == 3 * 4096


def test_read_listener_can_reenter_and_raise(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = ObjectKey(b"nested", "model", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    for _ in range(3):
        l1.reserve_read([key])
        l1.finish_read([key])
    assert l1._read_turns.hot
    listener = L1EvictionPolicy(LRUEvictionPolicy())

    def nested(keys: list[ObjectKey]) -> None:
        assert l1.unsafe_read(keys)[key][0] == L1Error.SUCCESS
        raise ValueError("listener failed")

    monkeypatch.setattr(listener, "on_l1_keys_reserved_read", nested)
    l1.register_listener(listener)
    with pytest.raises(ValueError, match="listener failed"):
        l1.reserve_read([key])
    l1.unregister_listener(listener)
    assert l1._read_turns.owner is None
    assert l1.finish_read([key]) == {key: L1Error.SUCCESS}


def test_writer_reentry_does_not_wait_for_blocked_reader(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    if l1._owns_lock():
        pytest.skip("No lock ownership probe")
    l1._read_turns.hot = True
    key = ObjectKey(b"pending", "model", 0)
    listener = L1EvictionPolicy(LRUEvictionPolicy())
    admitted = Event()
    turns = type(l1._read_turns)
    enter = turns.__enter__

    def signal(turn) -> None:
        enter(turn)
        admitted.set()

    monkeypatch.setattr(turns, "__enter__", signal)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with l1._lock:
            reader = pool.submit(l1.reserve_read, [key])
            assert admitted.wait(timeout=5)

            # The admitted reader is waiting for the writer's RLock.
            # Fail immediately if the callback tries to join its queue.
            def unexpected(turn) -> None:
                pytest.fail("nested read queued behind its own manager lock")

            monkeypatch.setattr(turns, "__enter__", unexpected)
            monkeypatch.setattr(listener, "on_l1_keys_write_finished", l1.touch_keys)
            l1.register_listener(listener)
            l1.reserve_write([key], [False], _LAYOUT)
            assert l1.finish_write([key]) == {key: L1Error.SUCCESS}
            l1.unregister_listener(listener)
        assert reader.result(timeout=5)[key][0] == L1Error.SUCCESS
    monkeypatch.setattr(turns, "__enter__", enter)
    assert l1.finish_read([key]) == {key: L1Error.SUCCESS}


def test_interrupted_read_leaves_no_waiter(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = l1._read_turns

    def interrupt(condition) -> None:
        raise InterruptedError

    with turns:
        with monkeypatch.context() as patch:
            patch.setattr(Condition, "wait", interrupt)
            with pytest.raises(InterruptedError):
                with turns:
                    pytest.fail("admitted a second reader")
        assert not turns._waiting


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_repeated_reads_follow_the_live_request(l1: RustDramL1Manager) -> None:
    left, right = keys = [ObjectKey(x, "m", 0) for x in (b"a", b"b")]
    writes = l1.reserve_write(keys, [False, False], _LAYOUT)
    l1.finish_write(keys)
    for _ in range(3):
        l1.reserve_read(keys)
        l1.finish_read(keys)
    # Keep the first key and length unchanged, replace the second key.
    keys[1] = ObjectKey(b"c", "m", 0)
    results = l1.reserve_read(keys)
    assert results[keys[1]] == (L1Error.KEY_NOT_EXIST, None)
    assert l1.is_key_evictable(right)
    l1.finish_read([left])
    keys[1] = ObjectKey(b"b", "m", 0, extra_attributes={"new": True})
    alias = ref(keys[1])
    results = l1.reserve_read(keys)
    assert list(results)[1] is keys[1]
    assert results[right][1] is not None and writes[right][1] is not None
    assert results[right][1].data_ptr == writes[right][1].data_ptr
    l1.finish_read(keys)
    del keys, results
    assert alias() is None


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_partial_writer_abort_releases_snapshot_before_retry(
    l1: RustDramL1Manager,
) -> None:
    """An aborted position must return to a full pool before its peers finish."""
    a, b = keys = [ObjectKey(k, "m", 0) for k in (b"a", b"b")]
    l1.reserve_write(keys, [False, False], _LAYOUT, "tag")
    keys.reverse()
    assert l1.finish_write_and_delete([a], "tag") == {a: L1Error.SUCCESS}
    assert l1.get_memory_usage()[0] == 4096
    replacement = l1.reserve_write([a], [False], _LAYOUT, "tag")[a][1]
    assert replacement is not None
    assert l1.finish_write(keys, "tag") == dict.fromkeys(keys, L1Error.SUCCESS)
    read = l1.reserve_read(keys)
    current = read[a][1]
    assert current is not None and current.data_ptr == replacement.data_ptr
    assert l1.finish_read(keys) == dict.fromkeys(keys, L1Error.SUCCESS)


def test_read_rows_keep_alias_order_and_release_the_last_view(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"a", "model", 0)
    alias = ObjectKey(identity=key.identity, extra_attributes={"new": True})
    missing = ObjectKey(b"b", "model", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    rows = l1.reserve_read([alias, missing, key])
    assert list(rows) == [key, missing] and next(iter(rows)) is alias
    assert rows[missing] == (L1Error.KEY_NOT_EXIST, None)
    first = rows[key]
    second = l1.unsafe_read([key])[key]
    assert first is not second and first[1] is not None and second[1] is not None
    assert first[1] is not second[1]
    assert first[1].data_ptr == second[1].data_ptr
    view = ref(first[1])
    del rows, first, second
    assert view() is None
    # The allocation stays resident independently of the expired lease.
    assert l1.unsafe_read([key])[key][1] is not None
    assert l1.finish_read([key], 2) == {key: L1Error.SUCCESS}
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("shape", [(1024,), (16, 64)])
def test_full_typed_read_keeps_exported_storage(
    l1: RustDramL1Manager, shape: tuple[int, ...]
) -> None:
    key = ObjectKey(b"full", "m", 0)
    layout = MemoryLayoutDesc([torch.Size(shape)], [torch.float32])
    writer = l1.reserve_write([key], [False], layout)[key][1]
    assert writer is not None and writer.tensor is not None
    writer.tensor.fill_(3.5)
    l1.finish_write([key])
    reader = l1.reserve_read([key])[key][1]
    assert reader is not None
    tensor = reader.tensor
    assert tensor is not None and tensor.dtype == torch.float32
    assert tensor.shape == shape and tensor.data_ptr() == writer.data_ptr
    l1.finish_read([key])
    l1.delete([key])
    del reader, writer
    assert l1.get_memory_usage()[0] == 4096
    assert torch.all(tensor == 3.5)
    del tensor
    assert l1.get_memory_usage()[0] == 0


def test_tensor_read_materializes_only_private_state(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = ObjectKey(b"tensor", "m", 0)
    writer = l1.reserve_write([key], [False], _LAYOUT)[key][1]
    assert writer is not None and writer.raw_tensor is not None
    writer.raw_tensor.fill_(7)
    l1.finish_write([key])
    del writer
    obj = l1.reserve_read([key])[key][1]
    assert obj is not None
    with monkeypatch.context() as patch:

        def unexpected(*args: object) -> None:
            pytest.fail("a tensor-only read built a mutable compatibility object")

        patch.setattr(l1._pool, "read_view", unexpected)
        tensor = obj.tensor
        assert tensor is not None and tensor.tolist() == [7] * 8
    # Once metadata escapes, tensor reads must observe its live shape.
    obj.metadata.shape = torch.Size([2, 4])
    reshaped = obj.tensor
    assert reshaped is not None and reshaped.shape == (2, 4)
    l1.finish_read([key])
    l1.delete([key])
    del obj, reshaped
    assert l1.get_memory_usage()[0] == 4096
    assert tensor.tolist() == [7] * 8
    del tensor
    assert l1.get_memory_usage()[0] == 0


def test_prefetch_tracks_only_hits_and_rolls_back_failed_callback(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = ObjectKey(b"hit", "m", 0)
    missing = ObjectKey(b"miss", "m", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    assert l1.reserve_prefetch_hits([missing, key], 2) == [1]
    assert l1.get_prefetch_locked_bytes() == 8
    listener = L1EvictionPolicy(LRUEvictionPolicy())

    def fail(keys: list[ObjectKey]) -> None:
        assert keys == [key, key]
        raise ValueError("listener failed")

    monkeypatch.setattr(listener, "on_l1_keys_reserved_read", fail)
    l1.register_listener(listener)
    with pytest.raises(ValueError, match="listener failed"):
        l1.reserve_prefetch_hits([key, key], 1)
    l1.finish_read([key])
    assert not l1.is_key_evictable(key)
    l1.finish_read([key])
    assert l1.is_key_evictable(key)
    assert l1.get_prefetch_locked_bytes() == 0

    def replace(keys: list[ObjectKey]) -> None:
        l1.clear(force=True)
        l1.reserve_write([key], [False], _LAYOUT)
        l1.finish_write([key])
        monkeypatch.setattr(listener, "on_l1_keys_reserved_read", lambda _: None)
        l1.reserve_read([key])
        raise ValueError("replaced")

    monkeypatch.setattr(listener, "on_l1_keys_reserved_read", replace)
    with pytest.raises(ValueError, match="replaced"):
        l1.reserve_prefetch_hits([key], 1)
    assert not l1.is_key_evictable(key)
    l1.finish_read([key])
    assert l1.is_key_evictable(key)


def test_batch_reuse_checks_every_identity_and_never_caches_hits(
    l1: RustDramL1Manager,
) -> None:
    a, b = (ObjectKey(chunk, "model", 0) for chunk in (b"a", b"b"))
    keys = [a, b]
    batch = l1._batch(keys)
    assert l1._batch(keys.copy()) is batch
    keys[1] = ObjectKey(b"b", "model", 0, cache_salt="other")
    assert l1._batch(keys)[1].cache_salt == "other"
    keys[1] = b
    assert l1.reserve_read(keys)[a][0] == L1Error.KEY_NOT_EXIST
    assert l1.reserve_write([a], [False], _LAYOUT)[a][0] == L1Error.SUCCESS
    assert l1.finish_write([a])[a] == L1Error.SUCCESS
    assert l1.reserve_read(keys)[a][0] == L1Error.SUCCESS
    assert l1.finish_read([a])[a] == L1Error.SUCCESS
    assert l1.delete([a])[a] == L1Error.SUCCESS
    assert l1.reserve_read(keys)[a][0] == L1Error.KEY_NOT_EXIST


def test_transfer_regions_preserve_holes_and_current_lengths(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"region", "model", 0)
    batch = l1._batch([key, key])
    writers = l1._reserve_transfer_batch(batch, _LAYOUT, "store")
    first = writers.host_regions()[0]
    assert first is not None and first[1:] == (0, 8)
    assert not list(writers.materialized_objects())
    obj = writers[0]
    assert obj is not None
    obj.set_used_size(2)
    assert writers.host_regions() == [(obj.data_ptr, 0, 2), None]
    l1._finish_transfer_batch(batch, writers, "store", False, None)


def test_batch_results_keep_order_grants_and_independent_lifetimes(
    l1: RustDramL1Manager,
) -> None:
    first = ObjectKey(b"a", "model", 0, extra_attributes={"request": 1})
    alias = ObjectKey(b"a", "model", 0, extra_attributes={"request": 2})
    missing = ObjectKey(b"b", "model", 0)
    l1.reserve_write([first], [False], _LAYOUT)
    l1.finish_write([first])
    assert l1.reserve_read([]) == {}
    assert l1.unsafe_read([first, missing]) == {
        first: (L1Error.KEY_NOT_READABLE, None),
        missing: (L1Error.KEY_NOT_EXIST, None),
    }
    rows = l1.reserve_read([alias, missing, first])
    assert type(rows) is dict and type(rows[first]) is tuple
    assert list(rows) == [first, missing] and next(iter(rows)) is alias
    assert rows[missing] == (L1Error.KEY_NOT_EXIST, None)
    lease = rows[first][1]
    assert lease is not None
    ref = weakref.ref(lease)
    rows.clear()
    assert l1.finish_read([first])[first] is L1Error.SUCCESS
    other = l1.unsafe_read([first])[first][1]
    assert other is not None and other is not lease
    assert other.data_ptr == lease.data_ptr
    del lease
    assert ref() is None
    assert l1.finish_read([first])[first] is L1Error.SUCCESS
    l1.delete([first])
    assert l1.get_memory_usage()[0] == 4096
    del other
    assert l1.get_memory_usage()[0] == 0


def test_recycled_read_allocations_still_collect_view_cycles(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"recycle", "model", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    l1.reserve_read([key])
    for _ in range(3):
        lease = l1.unsafe_read([key])[key][1]
        assert lease is not None and gc.is_tracked(lease)
        ref = weakref.ref(lease)
        assert lease.is_valid()
        lease.invalidate()
        del lease
        assert ref() is None
    for _ in range(2):
        lease = l1.unsafe_read([key])[key][1]
        assert lease is not None and gc.is_tracked(lease)
        ref = weakref.ref(lease)
        lease.back_reference = lease
        del lease
        gc.collect()
        assert ref() is None
    l1.finish_read([key])
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 0


def test_read_leases_materialize_once_and_keep_independent_state(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    # First Party
    from lmcache.v1.distributed.l1_manager import rust_dram
    from lmcache.v1.memory_management import TensorMemoryObj

    key = ObjectKey(b"read", "model", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    created = 0
    original = rust_dram._RustLeasedMemoryObj

    def materialize(*args: object, **kwargs: object) -> TensorMemoryObj:
        nonlocal created
        created += 1
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rust_dram, "_RustLeasedMemoryObj", materialize)
    first = l1.reserve_read([key])[key][1]
    second = l1.unsafe_read([key])[key][1]
    assert isinstance(first, TensorMemoryObj) and isinstance(second, TensorMemoryObj)
    assert first is not second and first.data_ptr == second.data_ptr
    assert first.get_size() == second.shm_byte_length == 8
    assert created == 0
    assert first.pin() and first.is_pinned
    first.ref_count_up()
    first.invalidate()
    assert created == 1
    assert second.is_valid() and not second.is_pinned and second.get_ref_count() == 1
    assert created == 2
    assert first.unpin()
    first.ref_count_down()
    l1.finish_read([key])
    l1.delete([key])
    del first
    assert l1.get_memory_usage()[0] == 4096
    del second
    assert l1.get_memory_usage()[0] == 0


def test_native_reads_keep_regions_and_independent_fallbacks(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"packed-read", "model", 0)
    desc = MemoryLayoutDesc(list(_LAYOUT.shapes), list(_LAYOUT.dtypes))
    _, writer = l1.reserve_write([key], [False], desc)[key]
    assert writer is not None
    desc.shapes.clear()
    desc.dtypes.clear()
    assert writer.get_shape() == _LAYOUT.shapes[0]
    writer.set_used_size(4)
    l1.finish_write([key])
    del writer
    batch = l1._batch([key])
    deadline = time.monotonic() + 10
    native_deadline = l1.new_native_read_deadline()
    assert l1.lookup_native_prefix(batch, 0) == 1
    views = l1.read_native_batch(batch, deadline, native_deadline)
    assert isinstance(views, list) and len(views) == 1
    reads = l1._read_transfer_batch(batch, deadline, native_deadline)
    del views
    assert reads is not None
    region = reads.host_regions()[0]
    assert region is not None and region[1:] == (0, 4)
    assert not list(reads.materialized_objects())
    assert not reads._handles
    reordered = reads.with_positions(2, [1])
    assert reordered[0] is None and reordered[1] is reads[0]
    assert reads.handles[0] is reordered.handles[1]
    assert reads.host_regions()[0] == region
    l1.finish_native_read(batch, deadline, native_deadline)
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 4096
    del reads, reordered
    assert l1.get_memory_usage()[0] == 0


def test_batch_cache_releases_displaced_identities(l1: RustDramL1Manager) -> None:
    keys = [ObjectKey(chunk, "model", 0) for chunk in (b"a", b"b", b"c")]
    old = weakref.ref(keys[1].identity)
    batch = l1._batch(keys)
    assert l1._batch(keys.copy()) is batch
    keys.reverse()
    assert l1._batch(keys)[0].chunk_hash == b"c"
    keys.clear()
    next_key = ObjectKey(b"d", "model", 0)
    last = weakref.ref(next_key.identity)
    l1._batch([next_key])
    del next_key
    assert old() is None
    assert batch[1].chunk_hash == b"b"
    l1.close()
    assert last() is None


def test_batch_cache_reuses_live_requests_without_retaining_keys(
    l1: RustDramL1Manager,
) -> None:
    left = [ObjectKey(chunk, "model", 0) for chunk in (b"a", b"b")]
    right = [ObjectKey(b"c", "model", 0)]
    key = weakref.ref(left[0])
    tail = weakref.ref(left[1].identity)
    batch = l1._batch(left)
    other = l1._batch(right)
    assert l1._batch(left.copy()) is batch
    del left
    assert key() is None and tail() is None
    assert l1._batch(right) is other
    assert batch[1].chunk_hash == b"b"


def test_writer_leases_defer_views_and_keep_cycles_collectible(
    l1: RustDramL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    # First Party
    from lmcache.v1.distributed.l1_manager import rust_dram

    key = ObjectKey(b"writer", "model", 0)
    original = rust_dram._RustLeasedMemoryObj
    views = []

    def new_view(*args):
        views.append(1)
        return original(*args)

    monkeypatch.setattr(rust_dram, "_RustLeasedMemoryObj", new_view)
    l1.register_listener(L1EvictionPolicy(LRUEvictionPolicy()))
    writer = l1.reserve_write([key], [False], _LAYOUT)[key][1]
    assert writer is not None and writer.get_size() == 8
    assert not writer.is_temporary and not writer.is_pinned
    assert l1.finish_write([key])[key] == L1Error.SUCCESS
    assert not views
    vars(writer)["extra"] = writer
    assert len(views) == 1
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 4096
    ref = weakref.ref(writer)
    del writer
    gc.collect()
    assert ref() is None and l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_hot_reads_revalidate_order_and_never_own_requests(
    l1: RustDramL1Manager,
) -> None:
    keys = [ObjectKey(h, "model", 0) for h in (b"one", b"two")]
    l1.reserve_write(keys, [False] * 2, _LAYOUT)
    l1.finish_write(keys)
    for _ in range(3):
        l1.reserve_read(keys)
        l1.finish_read(keys)
    old = weakref.ref(keys[1])
    keys[1] = ObjectKey(b"missing", "model", 0)
    assert old() is None
    assert l1.reserve_read(keys)[keys[1]] == (L1Error.KEY_NOT_EXIST, None)
    l1.finish_read(keys)
    anchor = weakref.ref(keys[0])
    del keys
    assert anchor() is None


def test_unowned_public_commit_distinguishes_transfer_writer(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"transfer", "model", 0)
    assert l1.finish_write([key, key]) == {key: L1Error.KEY_NOT_EXIST}
    batch = l1._batch([key])
    writers = l1.reserve_write_batch(batch, _LAYOUT, "store")
    assert isinstance(writers, list)
    assert l1.finish_write([key], "store") == {key: L1Error.KEY_IN_WRONG_STATE}
    assert l1.finish_write([key]) == {key: L1Error.KEY_NOT_EXIST}
    l1.finish_write_batch(batch, writers, "store", False, None)
    assert l1.finish_write([key], "store") == {key: L1Error.KEY_NOT_EXIST}


def test_policy_keys_preserve_tags_and_private_snapshots(l1: RustDramL1Manager) -> None:
    # First Party
    from lmcache.v1.distributed.l1_manager.rust_dram import _policy_key

    empty = ObjectKey(b"a", "m", 3, 7, "tenant")
    tagged = ObjectKey(b"a", "m", 3, 7, "tenant", tags={"zone": "us"})
    batch = l1._batch([empty, tagged])
    assert not batch[0].has_tags and batch[1].has_tags
    assert _policy_key(batch[0]) == empty
    assert (
        _policy_key(batch[0]).identity.tags is not _policy_key(batch[0]).identity.tags
    )
    assert _policy_key(batch[1]) == tagged
    assert _policy_key(tagged.identity) == tagged


def test_batch_with_digest_subclass_does_not_retain_tail_identity(
    l1: RustDramL1Manager,
) -> None:
    class Digest(bytes):
        pass

    anchor = ObjectKey(b"first", "model", 0)
    tail = ObjectKey(Digest(b"second"), "model", 0)
    identity = weakref.ref(tail.identity)
    batch = l1._batch([anchor, tail])
    del tail
    assert identity() is None
    assert batch[0].chunk_hash == anchor.chunk_hash
    assert batch[1].chunk_hash == b"second"


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_ordered_views_require_every_lock_and_preserve_duplicates(
    l1: RustDramL1Manager,
) -> None:
    a, b = keys = [ObjectKey(h, "model", 0) for h in (b"a", b"b")]
    writers = l1.reserve_write(keys, [False, False], _LAYOUT)
    l1.finish_write(keys)
    assert l1.read_locked_views([]) == []
    assert l1.reserve_prefetch_hits([a], 1) == [0]
    assert l1.read_locked_views(keys) is None
    assert l1.reserve_prefetch_hits([b], 1) == [0]
    views = l1.read_locked_views([b, a, b])
    assert views is not None
    left, middle, right = views
    assert left is not right and left.data_ptr == right.data_ptr
    assert middle.data_ptr != left.data_ptr
    assert left.pin() and not right.is_pinned and left.unpin()
    assert l1.finish_read(keys) == dict.fromkeys(keys, L1Error.SUCCESS)
    assert l1.read_locked_views(keys) is None
    del writers, views, left, middle
    l1.delete(keys)
    assert l1.get_memory_usage()[0] == 4096
    del right
    assert l1.get_memory_usage()[0] == 0


def test_unobserved_rows_drop_weakrefs_before_allocation_reuse(
    l1: RustDramL1Manager,
) -> None:
    """A saved tuple keeps only its own lease, even after close."""
    key = ObjectKey(b"row", "m", 0)
    l1.reserve_write([key], [False], _LAYOUT)
    l1.finish_write([key])
    saved = l1.reserve_read([key])[key]
    called: list[object] = []
    for _ in range(20):
        lease = l1.unsafe_read([key])[key][1]
        assert lease is not None and lease is not saved[1]
        ref = weakref.ref(lease, called.append)
        del lease
        assert ref() is None and called[-1] is ref
    assert len(called) == 20
    assert l1.finish_read([key]) == {key: L1Error.SUCCESS}
    l1.close()
    assert saved[1] is not None and saved[1].get_size() == 8
    del saved
    assert l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("l1", [520], indirect=True)
def test_cold_read_hashes_stop_at_a_hole_or_changed_identity(
    l1: RustDramL1Manager,
) -> None:
    """Keep current keys on both sides of the bounded cold hash cache."""
    keys = [ObjectKey(i.to_bytes(4, "big"), "m", 0) for i in range(520)]
    l1.reserve_write(keys, [False] * len(keys), _LAYOUT)
    l1.finish_write(keys)
    l1.reserve_read(keys)
    rebuilt = [
        ObjectKey(identity=k.identity, extra_attributes={"i": i})
        for i, k in enumerate(keys)
    ]
    read = l1.unsafe_read(rebuilt)
    assert all(a is b for a, b in zip(read, rebuilt, strict=True))
    assert all(read[k][0] == L1Error.SUCCESS for k in keys)
    assert l1.finish_read(rebuilt) == dict.fromkeys(keys, L1Error.SUCCESS)

    missing = ObjectKey(b"gone", "m", 0)
    mixed = [keys[0], missing, *keys[2:]]
    l1.reserve_read(mixed)
    mixed[2], mixed[3] = mixed[3], mixed[2]
    results = l1.unsafe_read(mixed)
    assert results[missing] == (L1Error.KEY_NOT_EXIST, None)
    assert results[keys[2]][0] == L1Error.SUCCESS
    assert l1.finish_read(mixed)[missing] == L1Error.KEY_NOT_EXIST
    assert all(l1.is_key_evictable(k) for k in keys)


def test_inline_tensor_preserves_layout_and_escaped_storage(
    l1: RustDramL1Manager,
) -> None:
    key = ObjectKey(b"inline", "model", 0)
    layout = MemoryLayoutDesc([torch.Size([2, 3])], [torch.float32])
    _, writer = l1.reserve_write([key], [False], layout)[key]
    assert writer is not None
    original = writer.tensor
    assert original is not None and original.shape == (2, 3)
    original.fill_(17)
    original.transpose_(0, 1)
    assert writer.tensor is not None and writer.tensor.shape == (2, 3)
    del original, writer
    assert l1.finish_write([key])[key] == L1Error.SUCCESS
    assert l1.reserve_prefetch_hits([key], 1) == [0]
    views = l1.read_locked_views([key])
    assert views is not None
    escaped = views[0].tensor
    assert escaped is not None and escaped.dtype == torch.float32
    assert escaped.data_ptr() == views[0].data_ptr
    assert escaped.shape == (2, 3)
    assert escaped.untyped_storage().nbytes() == 4096
    other = views[0].tensor
    assert other is not None and other is not escaped
    assert other.data_ptr() == escaped.data_ptr()
    other.transpose_(0, 1)
    assert escaped.shape == (2, 3)
    del other
    assert views[0].get_shape() == (2, 3)
    del views
    l1.finish_read([key])
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 4096
    assert torch.equal(escaped, torch.full((2, 3), 17.0))
    del escaped
    assert l1.get_memory_usage()[0] == 0


def test_inline_narrowed_read_uses_byte_view(l1: RustDramL1Manager) -> None:
    key = ObjectKey(b"narrow", "model", 0)
    layout = MemoryLayoutDesc([torch.Size([4])], [torch.float32])
    _, writer = l1.reserve_write([key], [False], layout)[key]
    assert writer is not None
    writer.set_used_size(3)
    writer.byte_array.cast("B")[:] = b"abc"
    assert l1.finish_write([key])[key] == L1Error.SUCCESS
    assert l1.reserve_prefetch_hits([key], 1) == [0]
    views = l1.read_locked_views([key])
    assert views is not None
    tensor = views[0].tensor
    assert tensor is not None and tensor.dtype == torch.uint8
    assert tensor.tolist() == [97, 98, 99]
    assert l1.finish_read([key])[key] == L1Error.SUCCESS


@pytest.mark.parametrize("l1", [4], indirect=True)
def test_repeated_writes_validate_order_and_use_current_flags(
    l1: RustDramL1Manager,
) -> None:
    a, b, c = [ObjectKey(bytes([i]), "m", 0) for i in range(3)]
    keys = [a, b, c]
    l1.reserve_write(keys, [False] * 3, _LAYOUT)
    l1.finish_write(keys)
    alias = ObjectKey(identity=b.identity, extra_attributes={"request": 2})
    current = [a, alias, c]
    refused = l1.reserve_write(current, [False] * 3, _LAYOUT)
    assert all(r == (L1Error.KEY_NOT_WRITABLE, None) for r in refused.values())
    assert list(refused)[1] is alias and refused[b] == refused[alias]
    missing = l1.finish_write(current)
    assert list(missing)[1] is alias and missing[b] == L1Error.KEY_NOT_EXIST
    l1.delete(keys)
    rows = l1.reserve_write(current, [False, True, False], _LAYOUT)
    obj = rows[b][1]
    assert obj is not None and obj.is_temporary
    assert all(r is L1Error.SUCCESS for r in l1.finish_write([a, c, alias]).values())
    # A changed tail with the same first key must still be deduplicated.
    dup = l1.finish_write([a, b, alias])
    assert list(dup) == [a, b] and dup[b] == L1Error.KEY_NOT_EXIST
    del obj, rows, refused, missing, current, dup, alias
    ref = weakref.ref(a)
    del a, keys
    assert ref() is None


@pytest.mark.parametrize("l1", [3], indirect=True)
def test_write_order_preserves_identity_and_last_flag(l1: RustDramL1Manager) -> None:
    first = ObjectKey(b"one", "m", 0, extra_attributes={"request": 1})
    alias = ObjectKey(identity=first.identity, extra_attributes={"request": 2})
    second = ObjectKey(b"two", "m", 0)
    other = ObjectKey(b"three", "m", 0)
    rows = l1.reserve_write([first, second, alias], [True, False, False], _LAYOUT)
    assert list(rows) == [alias, second] and next(iter(rows)) is first
    obj = rows[alias][1]
    assert obj is not None and not obj.is_temporary
    l1.reserve_write([other], [False], _LAYOUT)
    assert l1.finish_write([first, second]) == {
        first: L1Error.SUCCESS,
        second: L1Error.SUCCESS,
    }
    assert l1.finish_write([other]) == {other: L1Error.SUCCESS}
    assert all(l1.is_key_evictable(k) for k in rows)


@pytest.mark.parametrize("l1", [130], indirect=True)
def test_ordered_hits_recheck_replaced_rows(l1: RustDramL1Manager) -> None:
    keys = [ObjectKey(i.to_bytes(4, "big"), "m", 0) for i in range(129)]
    l1.reserve_write(keys, [False] * len(keys), _LAYOUT)
    l1.finish_write(keys)
    assert l1.reserve_prefetch_hits(keys, 1) == list(range(len(keys)))
    assert l1.read_locked_views(keys) is not None
    l1.finish_read(keys)
    l1.delete([keys[0]])
    replacement = ObjectKey(b"new", "m", 0)
    l1.reserve_write([replacement], [False], _LAYOUT)
    l1.finish_write([replacement])
    assert l1.reserve_prefetch_hits(keys, 1) == list(range(1, len(keys)))
    assert l1.read_locked_views(keys) is None
    assert l1.is_key_evictable(replacement)
    l1.finish_read(keys[1:])
    assert l1.get_prefetch_locked_bytes() == 0


def test_single_owner_requires_exact_dict_order(l1: RustDramL1Manager) -> None:
    first, second = (ObjectKey(b, "m", 0) for b in (b"a", b"b"))
    owners = dict.fromkeys([first, second], l1.l1_manager_id)
    assert l1.single_owner_keys([first, second], owners) == [first, second]
    assert l1.single_owner_keys([first, first], owners) is None
    assert l1.single_owner_keys([second, first], owners) is None
    assert (
        l1.single_owner_keys([ObjectKey(identity=first.identity), second], owners)
        is None
    )
    owners[second] = -1
    assert l1.single_owner_keys([first, second], owners) is None


@pytest.mark.parametrize("l1", [2], indirect=True)
@pytest.mark.parametrize("shape", [torch.Size([1024]), torch.Size([32, 32])])
def test_dense_views_reuse_layout_but_retain_distinct_blocks(
    l1: RustDramL1Manager, shape: torch.Size
) -> None:
    keys = [ObjectKey(bytes([i]), "dense", 0) for i in range(2)]
    layout = MemoryLayoutDesc([shape], [torch.float32])
    writes = l1.reserve_write(keys, [False, False], layout)
    for i, key in enumerate(keys):
        obj = writes[key][1]
        assert obj is not None
        tensor = obj.tensor
        assert tensor is not None
        tensor.fill_(i + 1)
    del tensor, obj, writes
    l1.finish_write(keys)
    assert l1.reserve_prefetch_hits(keys, 1) == [0, 1]
    views = l1.read_locked_views(keys)
    assert views is not None
    first, second = (v.tensor for v in views)
    assert first is not None and second is not None
    assert first.shape == second.shape == shape
    assert first.data_ptr() != second.data_ptr()
    assert first.data_ptr() == views[0].data_ptr
    assert second.data_ptr() == views[1].data_ptr
    del views
    l1.finish_read(keys)
    l1.delete(keys)
    assert torch.equal(first, torch.ones(shape))
    assert torch.equal(second, torch.full(shape, 2.0))
    del first, second
    assert l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("l1", [512], indirect=True)
def test_prefetch_tracking_survives_swap_removal(l1: RustDramL1Manager) -> None:
    keys = [ObjectKey(i.to_bytes(4, "big"), "slots", 0) for i in range(512)]
    l1.reserve_write(keys, [False] * len(keys), _LAYOUT)
    l1.finish_write(keys)
    # Removing the first half moves locked tail entries into vacated rows.
    prefix, held = keys[:256], keys[256:]
    assert l1.reserve_prefetch_hits(held, 2) == list(range(len(held)))
    assert all(code is L1Error.SUCCESS for code in l1.delete(prefix).values())
    assert (
        l1.get_prefetch_locked_bytes()
        == len(held) * _LAYOUT.shapes[0].numel() * _LAYOUT.dtypes[0].itemsize
    )
    l1.finish_read(held)
    assert (
        l1.get_prefetch_locked_bytes()
        == len(held) * _LAYOUT.shapes[0].numel() * _LAYOUT.dtypes[0].itemsize
    )
    l1.finish_read(held)
    assert l1.get_prefetch_locked_bytes() == 0
    assert l1.reserve_prefetch_hits(held, 1) == list(range(len(held)))
    l1.finish_read(held)
    assert l1.get_prefetch_locked_bytes() == 0


def test_inline_read_retains_retired_allocation_without_padding(
    l1: RustDramL1Manager,
) -> None:
    # First Party
    from lmcache.v1.multiprocess.modules.server_transfer import _inline_tensor
    from lmcache.v1.transport.tensor_wire import encode_tensors

    key = ObjectKey(b"inline", "model", 0)
    writer = l1.reserve_write([key], [False], _LAYOUT)[key][1]
    assert writer is not None and writer.tensor is not None
    writer.tensor.fill_(23)
    del writer
    l1.finish_write([key])
    l1.reserve_read([key])
    views = l1.read_locked_views([key])
    assert views is not None
    (reader,) = views
    del views
    view = _inline_tensor(reader)
    assert isinstance(view, tuple)
    assert len(view[2]) == 8
    # Mutable compatibility state must go through the ordinary tensor path.
    _ = reader.meta
    assert isinstance(_inline_tensor(reader), torch.Tensor)
    del reader
    l1.finish_read([key])
    l1.delete([key])
    assert l1.get_memory_usage()[0] == 4096
    assert encode_tensors([view]) == encode_tensors(
        [torch.full((8,), 23, dtype=torch.uint8)]
    )
    del view
    assert l1.get_memory_usage()[0] == 0


@pytest.mark.parametrize("l1", [2], indirect=True)
def test_inline_batch_packs_only_visible_bytes_in_request_order(
    l1: RustDramL1Manager,
) -> None:
    # First Party
    from lmcache.v1.transport.tensor_wire import encode_tensors

    keys = [ObjectKey(bytes([i]), "inline", 0) for i in (1, 2)]
    writes = l1.reserve_write(keys, [False, False], _LAYOUT)
    for i, key in enumerate(keys):
        writer = writes[key][1]
        assert writer is not None and writer.tensor is not None
        writer.tensor.fill_(i + 1)
    del writer, writes
    l1.finish_write(keys)
    l1.reserve_read(keys)
    readers = l1.read_locked_views(keys)
    assert readers is not None
    a, b = readers
    batch = type(a)._inline_batch
    assert batch([a, object()]) is None
    frames = batch([b, a, b])
    assert frames is not None
    assert [len(raw) for _, _, raw in frames] == [8, 8, 8]
    _ = a.meta
    assert batch([a, b]) is None
    del a, b, readers
    l1.finish_read(keys)
    l1.delete(keys)
    assert encode_tensors(frames) == encode_tensors(
        [torch.full((8,), value, dtype=torch.uint8) for value in (2, 1, 2)]
    )
