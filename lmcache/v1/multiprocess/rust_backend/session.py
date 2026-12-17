# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust session."""

# Standard
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional
import threading
import time

# First Party
from lmcache.v1.common.custom_types import CHUNK_HASH_BYTES, IPCCacheServerKey
from lmcache.v1.common.token_codec import num_packed_tokens
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess.session import Session as _BaseSession
from lmcache.v1.multiprocess.session import SessionManager as _BaseSessionManager

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed._rust_core import (
        NativeReadDeadline,
        NativeSession,
        ObjectKeyBatch,
    )
    from lmcache.v1.distributed.l1_manager.rust_dram import RustDramL1Manager
    from lmcache.v1.multiprocess.engine_context import LayoutDescEntry


@dataclass
class NativeReadCapture:
    owner: "RustDramL1Manager"
    batch: "ObjectKeyBatch"
    start_chunk: int
    lookup_key: IPCCacheServerKey
    deadline: float
    native_deadline: "NativeReadDeadline"
    # Retried token lookups may need to release a retired range after the
    # request has switched prompts. Keep the original identities for FREE.
    packed: bytes = b""
    inline_source: "ObjectKeyBatch | None" = None
    _claimed: bytearray = field(init=False, repr=False)
    _claim_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self._claimed = bytearray(len(self.batch))

    def match(self, batch: "ObjectKeyBatch", start_chunk: int) -> bool:
        pos = start_chunk - self.start_chunk
        if pos == 0 and len(batch) == len(self.batch):
            return self.batch.matches(batch)
        return 0 <= pos <= len(self.batch) - len(batch) and self.batch[
            pos : pos + len(batch)
        ].matches(batch)

    def claim(
        self, start_chunk: int, length: int, *, whole: bool = False
    ) -> "ObjectKeyBatch":
        """Transfer this reader's positions at most once, before their TTL."""
        start = start_chunk - self.start_chunk
        stop = start + length
        if start < 0 or stop > len(self.batch):
            raise ValueError("Requested positions are outside the native read capture")
        with self._claim_lock:
            if time.monotonic() >= self.deadline:
                return self.batch[:0]
            already_claimed = self._claimed.find(1, start, stop) >= 0
            if whole and already_claimed:
                return self.batch[:0]
            if not already_claimed:
                selected = (
                    self.batch
                    if start == 0 and stop == len(self.batch)
                    else self.batch[start:stop]
                )
            else:
                selected = self.batch.select(
                    [i for i in range(start, stop) if not self._claimed[i]]
                )
            self._claimed[start:stop] = b"\x01" * length
            return selected

    def claim_page(self, start: int, length: int) -> "ObjectKeyBatch":
        """Claim only the reserved part of a valid page, even on a miss."""
        stop = min(start + length, self.start_chunk + len(self.batch))
        begin = max(start, self.start_chunk)
        if begin >= stop:
            return self.batch[:0]
        return self.claim(begin, stop - begin, whole=True)

    def finish(self, batch: "ObjectKeyBatch") -> None:
        if self.inline_source is not None:
            self.owner._finish_inline(batch, self.native_deadline)
        else:
            self.owner.finish_native_read(batch, self.deadline, self.native_deadline)


@dataclass
class Session(_BaseSession):
    _packed_hashes: bytes = field(default=b"", init=False, repr=False)
    _prefix: "NativeSession | None" = field(
        default=None, init=False, repr=False, compare=False
    )

    _native_read: NativeReadCapture | None = field(default=None, init=False, repr=False)

    _retired_native_reads: list[NativeReadCapture] = field(
        default_factory=list, init=False, repr=False
    )

    def update_from_key(self, key: IPCCacheServerKey) -> None:
        """Take the request's prompt from ``key``: its tokens or its hashes.

        For a key carrying client-computed chunk hashes of ``[0, key.end)``,
        the hashes of chunks not hashed yet are appended, as hashing the
        tokens would have; chunks already hashed keep their hashes, matching
        the token path, where :meth:`set_tokens` never rehashes them.

        Args:
            key: Key carrying ``token_bytes`` or ``chunk_hashes``.

        Raises:
            ValueError: If the key's hashes cannot be used (see
                :meth:`TokenHasher.client_chunk_hashes`).
        """
        if not key.chunk_hashes:
            self.set_tokens(key.token_bytes)
            return
        hashes = self.hasher.client_chunk_hashes(key)
        with self._lock:
            self._materialize_packed_prefix()
            if len(hashes) > self.num_chunks_processed:
                self.chunk_hashes.extend(hashes[self.num_chunks_processed :])
                self.num_chunks_processed = len(hashes)
                self.last_prefix_hash = hashes[-1]
            self.client_hashed_tokens = max(
                self.client_hashed_tokens, len(hashes) * self.hasher.chunk_size
            )

    def ingest_packed_hashes(self, key: IPCCacheServerKey) -> bytes:
        """Return the session's contiguous hashes, preserving its prior prefix."""
        if self.hasher.hash_algorithm_name != "blake3":
            raise ValueError(
                "Client-computed chunk hashes are blake3; this server hashes "
                f"tokens with {self.hasher.hash_algorithm_name!r}"
            )
        with self._lock:
            self._prefix = None
            if self.chunk_hashes:
                self._packed_hashes = b"".join(self.chunk_hashes)
                self.chunk_hashes.clear()
            hashes = key.chunk_hashes
            prior_len = len(self._packed_hashes)
            if len(hashes) > prior_len:
                self._packed_hashes = (
                    self._packed_hashes + hashes[prior_len:] if prior_len else hashes
                )
                self.num_chunks_processed = len(self._packed_hashes) // CHUNK_HASH_BYTES
                self.last_prefix_hash = self._packed_hashes[-CHUNK_HASH_BYTES:]
            self.client_hashed_tokens = max(
                self.client_hashed_tokens,
                len(hashes) // CHUNK_HASH_BYTES * self.hasher.chunk_size,
            )
            return self._packed_hashes

    def lookup_tokens(self, key: IPCCacheServerKey, hasher: TokenHasher) -> bytes:
        """Compute a speculative prompt without advancing the consumed prefix."""
        # First Party
        from lmcache.v1.distributed._rust_core import NativeSession

        with self._lock:
            self._set_tokens_locked(key.token_bytes)
            self._lookup_hashes = ()
            if self.hasher is hasher and (
                self._prefix is not None or not self.num_chunks_processed
            ):
                if self._prefix is None:
                    self._prefix = NativeSession(hasher.chunk_size, hasher.none_hash)
                return self._prefix.lookup(self.tokens, key.end)
            # A compatibility caller may have already consumed a prefix.
            return b"".join(
                hasher.compute_packed_chunk_hashes(self.tokens, end=key.end)
            )

    def inline_hashes(self, key: IPCCacheServerKey) -> bytes:
        if key.chunk_hashes:
            return self.ingest_packed_hashes(key)
        with self._lock:
            if self._prefix is not None:
                hashes = self._prefix.resolve(key.token_bytes, key.end)
                self._set_tokens_locked(key.token_bytes)
                self._packed_hashes = self._prefix.committed
                self.num_chunks_processed = len(self._packed_hashes) // CHUNK_HASH_BYTES
                if self._packed_hashes:
                    self.last_prefix_hash = self._packed_hashes[-CHUNK_HASH_BYTES:]
                return hashes
        self.set_tokens(key.token_bytes)
        return b"".join(self.get_hashes(0, key.end))

    def get_packed_hashes(self) -> bytes:
        """Snapshot the cached packed prefix, if it covers the prompt."""
        with self._lock:
            if self.tokens and (
                self._prefix is None
                or self.num_chunks_processed
                != num_packed_tokens(self.tokens) // self.hasher.chunk_size
            ):
                return b""
            return self._packed_hashes

    def _materialize_packed_prefix(self) -> None:
        """Expand the retained prefix only when a compatibility caller needs it."""
        self._prefix = None
        if self._packed_hashes:
            packed = self._packed_hashes
            self.chunk_hashes.extend(
                packed[i : i + CHUNK_HASH_BYTES]
                for i in range(0, len(packed), CHUNK_HASH_BYTES)
            )
            self._packed_hashes = b""

    def _compute_hash(self, end_chunk: int) -> None:
        """Compute rolling hashes up to end_chunk.

        Uses cached state to skip already-computed chunks.

        Args:
            end_chunk: Compute hashes up to (but not including) this chunk.
        """
        self._materialize_packed_prefix()
        super()._compute_hash(end_chunk)

    def begin_lookup(
        self, key: IPCCacheServerKey, layout: "LayoutDescEntry | None" = None
    ) -> None:
        """Record a new lookup and reset the previous lookup's result."""
        with self._lock:
            if self._native_read is not None and len(self._native_read.batch):
                self._retired_native_reads.append(self._native_read)
            self.lookup_ipc_key = key
            self.lookup_layout = layout
            self.prefetch_hit_chunks = -1
            self.prefetch_locked_gids = ()
            self._prefetch_owners.clear()
            self._native_read = None

    def record_prefetch_result(
        self,
        hit_chunks: int,
        locked_gids: tuple[int, ...],
        l1_owners: dict[ObjectKey, int] | None = None,
        native_read: NativeReadCapture | None = None,
    ) -> None:
        """Record the lock set acquired by the current lookup."""
        with self._lock:
            if (
                native_read is not None
                and self.lookup_ipc_key is not native_read.lookup_key
            ):
                self._retired_native_reads.append(native_read)
                return
            self.prefetch_hit_chunks = hit_chunks
            self.prefetch_locked_gids = locked_gids
            self._prefetch_owners = dict(l1_owners) if l1_owners is not None else {}
            self._native_read = native_read

    def get_native_read(self) -> NativeReadCapture | None:
        with self._lock:
            return self._native_read

    def get_retired_native_reads(self) -> tuple[NativeReadCapture, ...]:
        with self._lock:
            return tuple(self._retired_native_reads)


class SessionManager(_BaseSessionManager):
    _session_type = Session

    def get_or_create(
        self, request_id: str, hasher: TokenHasher | None = None
    ) -> Session:
        session = super().get_or_create(request_id, hasher)
        assert isinstance(session, Session)
        return session

    def get(self, request_id: str) -> Optional[Session]:
        session = super().get(request_id)
        assert session is None or isinstance(session, Session)
        return session

    def remove(self, request_id: str) -> Optional[Session]:
        session = super().remove(request_id)
        assert session is None or isinstance(session, Session)
        return session
