# SPDX-License-Identifier: Apache-2.0
"""Shared contracts and Python fallbacks for controller scheduling state."""

# Standard
from collections import deque
from typing import TYPE_CHECKING, Protocol
import select
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey, PrefetchTaskSpec
from lmcache.v1.distributed.rust_backend.config import ControllerImplementation
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform.event_notifier import HAS_EVENTFD, consume_fd

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed._rust_core import ControllerPoller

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


class _NativeStoreBudget:
    """Adapt Python memory views and keys to the native budget accounting."""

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


def create_store_budget(
    implementation: ControllerImplementation,
) -> _NativeStoreBudget | None:
    """Create the selected budget before the store registers an L1 listener."""
    if implementation == "python":
        return None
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


class _PythonControllerLoop:
    """Dispatch one ordered batch of controller operations per poll tick."""

    implementation = "python"

    def __init__(self, prefetch: bool) -> None:
        self._poller = select.poll()
        self._routes: dict[int, tuple[str, int]] = {}
        self._prefetch = prefetch

    def register(self, fd: int, kind: str, adapter: int = 0) -> None:
        """Register a notifier route before waiting for readiness."""
        self._poller.register(fd, select.POLLIN)
        self._routes[fd] = kind, adapter

    def unregister(self, fd: int) -> None:
        """Remove a notifier before its owner closes it."""
        self._poller.unregister(fd)
        del self._routes[fd]

    def poll(self, timeout_ms: int) -> tuple[list[str], set[int], set[int]]:
        """Return ordered operations, completed store/lookups and completed loads."""
        submitted = False
        completed: set[int] = set()
        loaded: set[int] = set()
        for fd, flags in self._poller.poll(timeout_ms):
            if not flags & select.POLLIN:
                continue
            try:
                consume_fd(fd)
            except OSError:
                pass
            kind, adapter = self._routes[fd]
            if kind == "submission":
                submitted = True
            elif kind == "completion":
                completed.add(adapter)
            elif kind == "load":
                loaded.add(adapter)
        actions = ["control"]
        if self._prefetch:
            if submitted:
                actions.append("submissions")
            if completed or loaded:
                actions.append("advance")
            actions.extend(("admit", "detach"))
        else:
            actions.append("writes")
            if completed:
                actions.append("complete")
            actions.extend(("submit", "detach", "retry"))
        return actions, completed, loaded

    def next_prefetch_step(
        self, looked_up: bool, lookups_done: bool, loads_done: bool
    ) -> str | None:
        """Choose the next phase after the worker reports its I/O outcome."""
        if not lookups_done:
            return None
        if looked_up:
            return "plan"
        return "finish" if loads_done else None


def create_controller_loop(
    implementation: ControllerImplementation, *, prefetch: bool
) -> "_PythonControllerLoop | ControllerPoller":
    """Select the scheduler that supplies the worker's ordered operations."""
    if implementation != "rust":
        return _PythonControllerLoop(prefetch)
    try:
        # First Party
        from lmcache.v1.distributed._rust_core import ControllerPoller
    except ImportError as exc:
        raise RuntimeError(
            "Rust controllers require the LMCache Rust extension"
        ) from exc
    return ControllerPoller(HAS_EVENTFD, prefetch)
