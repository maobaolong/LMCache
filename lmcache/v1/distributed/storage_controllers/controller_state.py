# SPDX-License-Identifier: Apache-2.0
"""Shared contracts and Python fallbacks for controller scheduling state."""

# Standard
from collections import OrderedDict, deque
from typing import Protocol
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey, PrefetchTaskSpec
from lmcache.v1.distributed.config import ControllerImplementation
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform.event_notifier import HAS_EVENTFD

_Request = tuple[int, PrefetchTaskSpec]
_TaskId = tuple[int, int]


class PrefetchQueue(Protocol):
    """Thread-safe queue with submission and owner-thread admission stages."""

    def next_id(self) -> int:
        """Allocate the next request identifier."""

    def submit(self, request_id: int, spec: PrefetchTaskSpec, high: bool) -> None:
        """Append a request with the supplied priority to the submission queue."""

    def drain_submissions(self) -> None:
        """Move producer submissions into their admission queues in FIFO order."""

    def peek(self) -> _Request | None:
        """Return the next request without taking it off the queue."""

    def pop(self) -> _Request | None:
        """Remove the next request, taking high priorities first."""

    def sizes(self) -> tuple[int, int, int]:
        """Return counts for the submission, normal and high-priority queues."""

    def clear(self) -> None:
        """Drop all queued requests."""


class _PythonPrefetchQueue:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 0
        self._submissions: list[tuple[_Request, bool]] = []
        self._normal: deque[_Request] = deque()
        self._high: deque[_Request] = deque()

    def next_id(self) -> int:
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
            return request_id

    def submit(self, request_id: int, spec: PrefetchTaskSpec, high: bool) -> None:
        with self._lock:
            self._submissions.append(((request_id, spec), high))

    def drain_submissions(self) -> None:
        with self._lock:
            for request, high in self._submissions:
                (self._high if high else self._normal).append(request)
            self._submissions.clear()

    def peek(self) -> _Request | None:
        with self._lock:
            pending = self._high or self._normal
            return pending[0] if pending else None

    def pop(self) -> _Request | None:
        with self._lock:
            pending = self._high or self._normal
            return pending.popleft() if pending else None

    def sizes(self) -> tuple[int, int, int]:
        with self._lock:
            return len(self._submissions), len(self._normal), len(self._high)

    def clear(self) -> None:
        with self._lock:
            retired = self._submissions, self._normal, self._high
            self._submissions, self._normal, self._high = [], deque(), deque()
        # A payload may run a destructor that re-enters the controller.
        del retired


class StoreBudget(Protocol):
    """Budget state for in-flight reads held by one store controller."""

    def record(
        self, task: _TaskId, deadline: int, keys: list[ObjectKey], objs: list[MemoryObj]
    ) -> None:
        """Account for the supplied read locks up to their monotonic deadline."""

    def expire(self, now: int) -> None:
        """Stop accounting for reads whose lock deadline has passed."""

    def finish(self, task: _TaskId) -> None:
        """Remove the task's accounting if the deadline has not done so already."""

    def bytes(self) -> int:
        """Return the sum of physical sizes of distinct accounted objects."""

    def clear(self) -> None:
        """Drop all accounting state."""


class _PythonStoreBudget:
    def __init__(self) -> None:
        self._tasks: OrderedDict[_TaskId, tuple[int, list[ObjectKey]]] = OrderedDict()
        self._keys: dict[ObjectKey, tuple[int, int]] = {}
        self._bytes = 0

    def record(
        self, task: _TaskId, deadline: int, keys: list[ObjectKey], objs: list[MemoryObj]
    ) -> None:
        for key, obj in zip(keys, objs, strict=True):
            holders, size = self._keys.get(key, (0, 0))
            if holders == 0:
                size = obj.get_physical_size()
                self._bytes += size
            self._keys[key] = (holders + 1, size)
        self._tasks[task] = deadline, keys

    def expire(self, now: int) -> None:
        while self._tasks:
            task, (deadline, _) = next(iter(self._tasks.items()))
            if deadline > now:
                break
            self.finish(task)

    def finish(self, task: _TaskId) -> None:
        reservation = self._tasks.pop(task, None)
        if reservation is None:
            return
        for key in reservation[1]:
            holders, size = self._keys[key]
            if holders == 1:
                del self._keys[key]
                self._bytes -= size
            else:
                self._keys[key] = (holders - 1, size)

    def bytes(self) -> int:
        return self._bytes

    def clear(self) -> None:
        self._tasks.clear()
        self._keys.clear()
        self._bytes = 0


class _NativeStoreBudget:
    def __init__(self) -> None:
        # First Party
        from lmcache.v1.distributed._rust_core import ObjectKeyBatch
        from lmcache.v1.distributed._rust_core import StoreBudget as NativeBudget

        self._budget = NativeBudget()
        self._batch_type = ObjectKeyBatch

    def record(
        self, task: _TaskId, deadline: int, keys: list[ObjectKey], objs: list[MemoryObj]
    ) -> None:
        batch = self._batch_type.from_identities([key.identity for key in keys])
        self._budget.record(
            task, deadline, batch, [obj.get_physical_size() for obj in objs]
        )

    def expire(self, now: int) -> None:
        self._budget.expire(now)

    def finish(self, task: _TaskId) -> None:
        self._budget.finish(task)

    def bytes(self) -> int:
        return self._budget.bytes()

    def clear(self) -> None:
        self._budget.clear()


def create_store_budget(implementation: ControllerImplementation) -> StoreBudget:
    """Create the selected budget before the store registers an L1 listener."""
    if implementation == "python":
        return _PythonStoreBudget()
    try:
        return _NativeStoreBudget()
    except ImportError as exc:
        raise RuntimeError(
            "Rust controllers require the LMCache Rust extension"
        ) from exc


def create_prefetch_queue(implementation: ControllerImplementation) -> PrefetchQueue:
    """Create the selected queue before the prefetch worker opens notifiers."""
    if implementation == "python":
        return _PythonPrefetchQueue()
    try:
        # First Party
        from lmcache.v1.distributed._rust_core import PrefetchQueue as NativeQueue
    except ImportError as exc:
        raise RuntimeError(
            "Rust controllers require the LMCache Rust extension"
        ) from exc
    return NativeQueue()


class ControllerPoller(Protocol):
    """Poll and consume controller notifier I/O in the native implementation."""

    def register(self, fd: int, flags: int) -> None:
        """Register a notifier before waiting for readiness."""

    def unregister(self, fd: int) -> None:
        """Remove a notifier before the adapter closes it."""

    def poll(self, timeout_ms: int) -> list[tuple[int, int]]:
        """Wait for readiness and drain the readable notifiers."""


def create_native_poller(
    implementation: ControllerImplementation,
) -> ControllerPoller | None:
    """Create the native poller only for the complete Rust scheduling mode."""
    if implementation != "rust":
        return None
    try:
        # First Party
        from lmcache.v1.distributed._rust_core import ControllerPoller as NativePoller
    except ImportError as exc:
        raise RuntimeError(
            "Rust controller polling requires the LMCache Rust extension"
        ) from exc
    return NativePoller(HAS_EVENTFD)
