# Store and prefetch scheduling state

Select the controller implementation with `--storage-controllers`.
`python` is the default. `rust-state` requires the Rust core and uses
native scheduling state with the Python control loops. The setting applies
to both tagged and legacy L1 configurations, independently of the L1 backend.

Store accounting tracks read-lock deadlines by adapter and task ID. A key's
physical size counts once even when several stores hold it. The controller
releases only its budget on expiry. Its existing completion or shutdown
path still handles the actual L1 read reservation. Rust uses the full
object key identity, including model, group, rank, salt and tags.

The prefetch queue gives request IDs to both the synchronous L1 route and
the asynchronous L2 route. It moves producer submissions in batches into
the high- and normal-priority queues. Admission inspects the eligible
head, retains it while the L1 lacks space, and starts it before later
requests in the same or lower priority. The native queue owns the ordering
and retains the Python request specification for the worker.

Policies, adapter calls, memory views and the lock cleanup maps remain
on the Python side. Both modes use the same StorageManager and adapter
contracts.


In `rust` mode the scheduler registers and drains notifier routes without the
GIL and returns ordered work. A store tick applies control changes and L1
writes, handles completions, admits queued groups, detaches drained adapters,
and retries deletions. Prefetch drains submissions, advances ready lookups
and loads, admits requests, and detaches drained adapters. The scheduler plans
after the last lookup and finishes after the last load. Python executes the
commands with the existing policy, adapter, bitmap and lease interfaces.
