# SPDX-License-Identifier: Apache-2.0
"""Shared controller state contracts independent of an accelerator or adapter."""

# Standard
from threading import Event, Thread
from unittest.mock import Mock
import select

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, PrefetchTaskSpec
from lmcache.v1.distributed.config import ControllerImplementation
from lmcache.v1.distributed.storage_controllers.controller_state import (
    create_native_poller,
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


def test_budget_counts_one_copy_across_adapters(
    implementation: ControllerImplementation,
) -> None:
    budget = create_store_budget(implementation)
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


def test_native_poll_drains_and_can_unregister_a_notifier() -> None:
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    poller = create_native_poller("rust")
    assert poller is not None
    notifier = create_event_notifier()
    try:
        fd = notifier.fileno()
        poller.register(fd, select.POLLIN)
        notifier.notify()
        assert poller.poll(0) == [(fd, select.POLLIN)]
        assert poller.poll(0) == []
        poller.unregister(fd)
        notifier.notify()
        assert poller.poll(0) == []
    finally:
        notifier.close()
