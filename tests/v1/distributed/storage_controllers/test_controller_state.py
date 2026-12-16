# SPDX-License-Identifier: Apache-2.0
"""Shared controller state contracts independent of an accelerator or adapter."""

# Standard
from threading import Event, Thread
from unittest.mock import Mock

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, PrefetchTaskSpec
from lmcache.v1.distributed.rust_backend.config import ControllerImplementation
from lmcache.v1.distributed.storage_controllers.controller_state import (
    create_controller_loop,
    create_prefetch_queue,
    create_store_budget,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import create_event_notifier


@pytest.fixture(params=["python", "rust-state"])
def implementation(request: pytest.FixtureRequest) -> ControllerImplementation:
    if request.param != "python":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
    return request.param


def test_native_budget_counts_one_copy_across_adapters() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    budget = create_store_budget("rust-state")
    assert budget is not None
    obj = Mock(spec=MemoryObj, **{"get_physical_size.return_value": 4096})
    first = ObjectKey(b"matching", "model", 0)
    equal = ObjectKey(b"matching", "model", 0)
    isolated = ObjectKey(b"matching", "model", 0, cache_salt="other")
    budget.record((0, 1), 5, [first, isolated], [obj, obj])
    budget.record((1, 1), 10, [equal], [obj])
    assert budget.bytes() == 8192
    budget.expire(5)
    assert budget.bytes() == 4096
    budget.finish((0, 1))
    assert budget.bytes() == 4096
    budget.finish((1, 1))
    assert budget.bytes() == 0


def test_submission_batch_keeps_priority_then_fifo(
    implementation: ControllerImplementation,
) -> None:
    queue = create_prefetch_queue(implementation)
    spec = Mock(spec=PrefetchTaskSpec)
    ids = [queue.next_id() for _ in range(4)]
    for request_id, high in zip(ids, (False, True, False, True), strict=True):
        queue.submit(request_id, spec, high)
    assert queue.peek() is None
    queue.drain_submissions()
    assert queue.sizes() == (0, 2, 2)
    assert queue.peek() == (ids[1], spec)
    assert [queue.pop() for _ in ids] == [(ids[i], spec) for i in (1, 3, 0, 2)]
    assert queue.sizes() == (0, 0, 0)


def test_clear_releases_request_payload_outside_the_queue_lock(
    implementation: ControllerImplementation,
) -> None:
    released = Event()
    queue = create_prefetch_queue(implementation)

    class ReleaseHook:
        def __del__(self) -> None:
            queue.sizes()
            released.set()

    payload = Mock(spec=PrefetchTaskSpec)
    payload.release_hook = ReleaseHook()
    queue.submit(queue.next_id(), payload, True)
    del payload

    worker = Thread(target=queue.clear, daemon=True)
    worker.start()
    worker.join(timeout=2)
    assert released.is_set()


@pytest.mark.parametrize("prefetch", [False, True], ids=["store", "prefetch"])
@pytest.mark.parametrize("implementation", ["python", "rust"])
def test_scheduler_routes_ready_work_in_phase_order(
    implementation: ControllerImplementation, prefetch: bool
) -> None:
    if implementation == "rust":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
    loop = create_controller_loop(implementation, prefetch=prefetch)
    submission = create_event_notifier()
    completion = create_event_notifier()
    load = create_event_notifier()
    try:
        loop.register(submission.fileno(), "submission")
        loop.register(completion.fileno(), "completion", 7)
        submission.notify()
        completion.notify()
        if prefetch:
            loop.register(load.fileno(), "load", 11)
            load.notify()
        actions, completed, loaded = loop.poll(0)
        expected = (
            ["control", "submissions", "advance", "admit", "detach"]
            if prefetch
            else ["control", "writes", "complete", "submit", "detach", "retry"]
        )
        assert actions == expected and completed == {7}
        assert loaded == ({11} if prefetch else set())
        assert loop.poll(0)[1] == set()
        loop.unregister(completion.fileno())
        completion.notify()
        assert loop.poll(0)[1] == set()
    finally:
        submission.close()
        completion.close()
        load.close()


@pytest.mark.parametrize("implementation", ["python", "rust"])
def test_prefetch_waits_for_each_phase_before_advancing(
    implementation: ControllerImplementation,
) -> None:
    if implementation == "rust":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
    loop = create_controller_loop(implementation, prefetch=True)
    assert loop.next_prefetch_step(True, False, True) is None
    assert loop.next_prefetch_step(True, True, True) == "plan"
    assert loop.next_prefetch_step(False, True, False) is None
    assert loop.next_prefetch_step(False, True, True) == "finish"
