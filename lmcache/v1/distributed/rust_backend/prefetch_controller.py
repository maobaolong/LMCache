# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust prefetch controller."""

# Standard
from collections.abc import Callable
import threading

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    ObjectKey,
    PrefetchPriority,
    PrefetchResult,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.rust_backend.config import ControllerImplementation
from lmcache.v1.distributed.rust_backend.internal_api import L1PrefetchProbe
from lmcache.v1.distributed.rust_backend.utils import resolve_l1_affinity
from lmcache.v1.distributed.storage_controllers.adapter_lifecycle import (
    AddAdapterOp,
    RemoveAdapterOp,
)
from lmcache.v1.distributed.storage_controllers.controller_state import (
    create_controller_loop,
    create_prefetch_queue,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PREFETCH_LOOP_POLL_TIMEOUT_MS,
    InFlightPrefetchRequest,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController as _BasePrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchPhase,
    PrefetchRequestId,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    _AdmissionWakeListener as _BaseAdmissionWakeListener,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    _build_request,
    _scatter_bitmaps_full_global,
    _tags_allowed,
    logger,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    PrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    Bitmap2D,
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.platform import (
    create_event_notifier,
)


class _AdmissionWakeListener(_BaseAdmissionWakeListener):
    def wants_key_batch(self, method: str) -> bool:
        return False

    def on_native_key_count(self, method: str, count: int) -> None:
        if count and method in (
            "on_l1_keys_read_finished",
            "on_l1_keys_deleted_by_manager",
            "on_l1_keys_write_finished",
        ):
            self._wake()


class PrefetchController(_BasePrefetchController):
    def __init__(
        self,
        l1_managers: list[L1ManagerInterface],
        l1_manager_descriptors: list[L1ManagerDescriptor],
        l2_adapters: list[L2AdapterInterface],
        adapter_descriptors: list[L2AdapterDescriptor],
        policy: PrefetchPolicy,
        inflight_watermark: float = 0.5,
        *,
        implementation: ControllerImplementation = "python",
        resolve_affinity: Callable[[L2AdapterConfigBase], int] | None = None,
    ) -> None:
        self._implementation = implementation
        self._queue = create_prefetch_queue(implementation)
        self._loop = create_controller_loop(implementation, prefetch=True)
        self._l1_managers: dict[int, L1ManagerInterface] = {
            desc.index: mgr
            for desc, mgr in zip(l1_manager_descriptors, l1_managers, strict=True)
        }
        self._l1_manager_descriptors: dict[int, L1ManagerDescriptor] = {
            desc.index: desc for desc in l1_manager_descriptors
        }

        self._l2_adapters: dict[int, L2AdapterInterface] = {
            desc.index: adapter
            for desc, adapter in zip(adapter_descriptors, l2_adapters, strict=True)
        }
        self._adapter_descriptors: dict[int, L2AdapterDescriptor] = {
            desc.index: desc for desc in adapter_descriptors
        }
        self._policy = policy
        self._resolve_affinity = resolve_affinity or self._resolve_default_affinity
        self._l2_affinity = {
            d.index: self._resolve_affinity(d.config) for d in adapter_descriptors
        }

        self._inflight_watermark = inflight_watermark

        # Adapters being removed: adapter id -> event set once detached.
        self._draining: dict[int, threading.Event] = {}

        # Control-plane queue for runtime add/remove, used by the internal
        # loop thread
        self._adapter_ops_lock = threading.Lock()
        self._pending_adapter_ops: list[AddAdapterOp | RemoveAdapterOp] = []
        self._adapter_ctrl_efd = create_event_notifier()

        # In-flight request tracking (background thread only)
        self._in_flight_requests: dict[PrefetchRequestId, InFlightPrefetchRequest] = {}
        self._submission_efd = create_event_notifier()

        # Thread-safe prefetch results (background -> external).  The condition
        # variable lets a WAIT_PREFETCH_STATUS handler block until a result is
        # published instead of busy-polling QUERY_PREFETCH_STATUS.
        self._prefetch_results_lock = threading.Lock()
        self._prefetch_results_cv = threading.Condition(self._prefetch_results_lock)
        self._completed_results: dict[PrefetchRequestId, PrefetchResult] = {}
        # Requests whose result is not yet published and is still wanted by a
        # caller (not abandoned).  Guarded by the results lock.
        self._requests_awaiting_result: set[PrefetchRequestId] = set()

        self._event_bus = get_event_bus()

        PrefetchController._gauge_target = self
        if not PrefetchController._gauges_registered:
            PrefetchController._gauges_registered = True
            register_gauge(
                "lmcache.l2_prefetch",
                "lmcache_mp.num_inflight_l2_loads",
                "L2 -> L1 prefetch load tasks currently executing, per adapter",
                lambda: (
                    PrefetchController._gauge_target.get_inflight_loads_observations()
                    if PrefetchController._gauge_target is not None
                    else []
                ),
            )
            register_gauge(
                "lmcache.l2_prefetch",
                "lmcache_mp.inflight_load_memory_usage_bytes",
                "L1 bytes reserved by in-flight L2 -> L1 prefetch loads, per adapter",
                lambda: (
                    PrefetchController._gauge_target.get_inflight_load_bytes_observations()
                    if PrefetchController._gauge_target is not None
                    else []
                ),
            )
            register_gauge(
                "lmcache.l2_prefetch",
                "lmcache_mp.l2_prefetch_adapters",
                (
                    "Count of L2 adapters attached to the prefetch controller, "
                    "tagged by ``state`` (active or draining)."
                ),
                lambda: (
                    PrefetchController._gauge_target.get_adapter_state_observations()
                    if PrefetchController._gauge_target is not None
                    else []
                ),
            )

        self._admission_listener = _AdmissionWakeListener(self._wake_pending_admission)
        self._stop_flag = threading.Event()
        self._thread = threading.Thread(
            target=self._prefetch_loop,
            daemon=True,
        )

    def submit_prefetch_request(
        self,
        spec: PrefetchTaskSpec,
    ) -> PrefetchRequestId:
        """
        Submit a prefetch request.

        Thread-safe. Can be called from any thread.

        Args:
            spec: The prefetch request inputs (see :class:`PrefetchTaskSpec`).

        Returns:
            A request ID for tracking via query_prefetch_result.

        Note:
            When the spec allows no L2 adapter (an empty
            ``allowed_l2_memory_tags``), or no L2 adapter is attached, the
            request is served from L1 on the calling thread and its result
            is queryable via query_prefetch_result once this returns.
        """
        request_id = self._queue.next_id()
        with self._prefetch_results_lock:
            self._requests_awaiting_result.add(request_id)

        allows_no_l2 = spec.allowed_l2_memory_tags == frozenset()
        if allows_no_l2 or not self._l2_adapters:
            request = _build_request(request_id, spec)
            self._lock_l1_keys(request)
            self._plan_load(request, {})
            self._finish_request(request)
            return request_id

        self._queue.submit(request_id, spec, spec.priority == PrefetchPriority.HIGH)
        self._submission_efd.notify()
        return request_id

    def report_status(self) -> dict:
        """Return a status dict for the prefetch controller."""
        is_healthy = self._thread.is_alive()
        submission_queue_size, pending_count, high_priority_count = self._queue.sizes()
        with self._prefetch_results_lock:
            completed_results_count = len(self._completed_results)
        # Snapshot the loop-owned table; reading a copy is safe from here.
        in_flight = list(self._in_flight_requests.copy().values())
        lookup_phase_count = sum(
            1 for request in in_flight if request.phase == PrefetchPhase.LOOKUP
        )
        return {
            "is_healthy": is_healthy,
            "thread_alive": is_healthy,
            "implementation": self._implementation,
            "loop_implementation": self._loop.implementation,
            "inflight_watermark": self._inflight_watermark,
            "submission_queue_size": submission_queue_size,
            "pending_queue_size": pending_count,
            "high_priority_queue_size": high_priority_count,
            "in_flight_request_count": len(in_flight),
            "lookup_phase_count": lookup_phase_count,
            "load_phase_count": len(in_flight) - lookup_phase_count,
            "completed_results_count": completed_results_count,
            "num_l2_adapters": len(self._l2_adapters),
            "num_active_adapters": len(self._l2_adapters) - len(self._draining),
            "num_draining_adapters": len(self._draining),
        }

    def _wake_pending_admission(self) -> None:
        # A blocked head stays in the queue until admitted. New requests wake
        # the loop themselves, so a release with empty queues needs no syscall.
        _, normal, high = self._queue.sizes()
        if normal or high:
            self._submission_efd.notify()

    def stop(self) -> None:
        """
        Signal the loop to stop and wait for the thread to join.

        Cleans up any in-flight requests (releases L1 write locks,
        L2 locks) before returning.
        """
        self._stop_flag.set()
        self._submission_efd.notify()
        self._thread.join()
        for manager in self._l1_managers.values():
            manager.unregister_listener(self._admission_listener)
        self._cleanup_in_flight_requests()
        self._queue.clear()
        self._submission_efd.close()
        self._adapter_ctrl_efd.close()

    def add_adapter(
        self,
        adapter_id: int,
        adapter: L2AdapterInterface,
        descriptor: L2AdapterDescriptor,
    ) -> None:
        """Blocking function to add a new adapter into the prefetch
        controller with the specified adapter ID and descriptor.

        Args:
            adapter_id: Stable id assigned by the StorageManager.
            adapter: The adapter instance to attach.
            descriptor: The adapter's descriptor (``descriptor.index`` must
                equal ``adapter_id``).

        Raises:
            ValueError: If no L1 manager has the memory tags the adapter
                wants.
            RuntimeError: If the background loop did not apply the op in
                time (e.g. the loop is not running).
        """
        # Raise on the caller's thread rather than in the loop thread.
        self._resolve_affinity(descriptor.config)
        op = AddAdapterOp(
            adapter_id=adapter_id,
            adapter=adapter,
            descriptor=descriptor,
            done=threading.Event(),
        )
        with self._adapter_ops_lock:
            self._pending_adapter_ops.append(op)
        self._adapter_ctrl_efd.notify()
        if not op.done.wait(timeout=PREFETCH_LOOP_POLL_TIMEOUT_MS / 1000 + 5.0):
            raise RuntimeError(
                f"PrefetchController did not attach adapter {adapter_id} in time"
            )

    def _prefetch_loop(self) -> None:
        """Execute prefetch operations in the order chosen by the scheduler."""
        self._loop.register(self._submission_efd.fileno(), "submission")
        self._loop.register(self._adapter_ctrl_efd.fileno(), "control")
        for adapter_id, adapter in self._l2_adapters.items():
            self._register_adapter_notifiers(adapter_id, adapter)

        while not self._stop_flag.is_set():
            actions, lookup, load = self._loop.poll(PREFETCH_LOOP_POLL_TIMEOUT_MS)
            if self._stop_flag.is_set():
                break
            for action in actions:
                try:
                    if action == "control":
                        self._apply_scheduled_adapter_ops()
                    elif action == "submissions":
                        self._queue.drain_submissions()
                    elif action == "advance":
                        self._advance_ready_requests(lookup, load)
                    elif action == "admit":
                        self._start_pending_requests()
                    elif action == "detach":
                        self._finish_scheduled_drains()
                except Exception:
                    logger.exception("Prefetch controller failed handling %s", action)

    def _advance_ready_requests(self, lookup: set[int], load: set[int]) -> None:
        for request in list(self._in_flight_requests.values()):
            try:
                self._advance_scheduled_request(request, lookup, load)
            except Exception:
                logger.exception(
                    "Error advancing prefetch request %d; aborting it",
                    request.request_id,
                )
                self._abort_request(request)

    def _advance_scheduled_request(
        self, request: InFlightPrefetchRequest, lookup: set[int], load: set[int]
    ) -> None:
        """Poll the current phase and carry out its scheduled transition."""
        looked_up = request.phase == PrefetchPhase.LOOKUP
        ready = lookup if looked_up else load
        if not ready:
            return
        if looked_up:
            self._poll_lookup_results(request, ready)
        else:
            self._poll_load_results(request, ready)
        step = self._loop.next_prefetch_step(
            looked_up, request.all_lookups_done(), request.all_loads_done()
        )
        if step == "plan":
            self._transition_to_load_phase(request)
            step = self._loop.next_prefetch_step(False, True, request.all_loads_done())
        if step == "finish":
            self._finish_request(request)
            self._retire_request(request)

    def _register_adapter_notifiers(
        self, adapter_id: int, adapter: L2AdapterInterface
    ) -> None:
        self._loop.register(
            adapter.get_lookup_and_lock_event_fd(), "completion", adapter_id
        )
        self._loop.register(adapter.get_load_event_fd(), "load", adapter_id)

    def _resolve_default_affinity(self, config: L2AdapterConfigBase) -> int:
        return resolve_l1_affinity(config, self._l1_managers)

    def _apply_scheduled_adapter_ops(self) -> None:
        """Apply queued add/remove ops on the prefetch loop thread."""
        with self._adapter_ops_lock:
            ops = self._pending_adapter_ops
            self._pending_adapter_ops = []
        for op in ops:
            if isinstance(op, AddAdapterOp):
                self._l2_affinity[op.adapter_id] = self._resolve_affinity(
                    op.descriptor.config
                )
                self._l2_adapters[op.adapter_id] = op.adapter
                self._adapter_descriptors[op.adapter_id] = op.descriptor
                self._register_adapter_notifiers(op.adapter_id, op.adapter)
                logger.info("PrefetchController attached adapter %d", op.adapter_id)
                op.done.set()
            elif isinstance(op, RemoveAdapterOp):
                if op.adapter_id not in self._l2_adapters:
                    op.done.set()
                    continue
                # Mark draining; new lookups skip it. The adapter stays
                # registered so in-flight requests can still complete.
                self._draining[op.adapter_id] = op.done
                logger.info(
                    "PrefetchController draining adapter %d (no new lookups routed)",
                    op.adapter_id,
                )

    def _finish_scheduled_drains(self) -> None:
        """Detach draining adapters no longer referenced by any request."""
        for adapter_id in list(self._draining):
            if self._adapter_in_use(adapter_id):
                continue
            adapter = self._l2_adapters.pop(adapter_id)
            self._adapter_descriptors.pop(adapter_id, None)
            self._l2_affinity.pop(adapter_id, None)
            lookup_efd = adapter.get_lookup_and_lock_event_fd()
            load_efd = adapter.get_load_event_fd()
            for efd in (lookup_efd, load_efd):
                try:
                    self._loop.unregister(efd)
                except (KeyError, OSError):
                    pass
            done = self._draining.pop(adapter_id)
            logger.info("PrefetchController detached adapter %d", adapter_id)
            done.set()

    def _start_pending_requests(self) -> None:
        """Start queued requests while L1 can admit them (see
        ``_can_admit_new_prefetch``): ``HIGH`` priority first, in arrival
        order, then ``NORMAL`` ones, none of which starts while a ``HIGH`` one
        waits.
        """
        while (item := self._queue.peek()) is not None:
            request_id, spec = item
            if not self._can_admit_new_prefetch(spec):
                return
            self._queue.pop()
            try:
                self._start_lookup_phase(request_id, spec)
            except Exception:
                logger.exception("Failed starting prefetch request %d", request_id)
                request = self._in_flight_requests.get(request_id)
                if request is not None:
                    self._abort_request(request)

    def _lock_l1_keys(self, request: InFlightPrefetchRequest) -> None:
        """Read-lock every key of the request that is resident in an allowed
        L1 manager and record the hits in ``l1_locked_keys`` and
        ``found_cells``.

        Args:
            request: The request whose keys are looked up.

        Note:
            Locks are taken regardless of the lock mode; under ``NO_LOCK``
            they are released when the request finishes.
        """
        flattened_keys = request.get_flattened_keys()
        num_rows = len(request.key_groups)
        num_cols = len(request.key_groups[0].keys)
        completed = False
        try:
            for l1_idx, l1_manager in self._l1_managers.items():
                if not _tags_allowed(
                    l1_manager.get_memory_tags(), request.allowed_l1_memory_tags
                ):
                    continue
                if isinstance(l1_manager, L1PrefetchProbe):
                    found = Bitmap2D.zeros(num_rows, num_cols)
                    request.key_states.l1_locked_keys[l1_idx] = found
                    for row, bitmap in zip(request.key_groups, found, strict=True):
                        hits = l1_manager.reserve_prefetch_hits(
                            row.keys, row.num_kv_readers
                        )
                        if len(hits) == num_cols:
                            bitmap.set_range(0, num_cols)
                        else:
                            bitmap.batched_set(hits)
                    request.found_cells += found
                    continue
                result = {
                    key: reserved
                    for row in request.key_groups
                    for key, reserved in l1_manager.reserve_read(
                        row.keys, row.num_kv_readers
                    ).items()
                }
                res_bitmap = Bitmap(len(flattened_keys))
                locked_keys: list[ObjectKey] = []
                for i, key in enumerate(flattened_keys):
                    error, _obj = result[key]
                    if error != L1Error.SUCCESS:
                        continue
                    res_bitmap.set(i)
                    locked_keys.append(key)
                # Hits stay pinned for the request until it is consumed, like
                # loads from L2, so they count against the watermark too.
                if locked_keys:
                    l1_manager.track_prefetch_locked(locked_keys)
                l1_found_bitmap = _scatter_bitmaps_full_global(
                    res_bitmap, num_rows, num_cols
                )
                request.key_states.l1_locked_keys[l1_idx] = l1_found_bitmap
                request.found_cells += l1_found_bitmap
            completed = True
        finally:
            if not completed:
                self._release_all_locks(request)
