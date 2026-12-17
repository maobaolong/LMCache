# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust engine context."""

# Standard
from typing import TYPE_CHECKING

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import _lookup_kv_ranks
from lmcache.v1.distributed.rust_backend.api import ipc_key_to_native_batch
from lmcache.v1.multiprocess.engine_context import (
    MPCacheServerContext as _BaseMPCacheServerContext,
)
from lmcache.v1.multiprocess.engine_context import (
    check_chunk_hash_key,
)
from lmcache.v1.multiprocess.rust_backend.session import (
    NativeReadCapture,
    SessionManager,
)
from lmcache.v1.transport.errors import InvalidRequestError

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed._rust_core import ObjectKeyBatch


class MPCacheServerContext(_BaseMPCacheServerContext):
    _session_manager: SessionManager

    def _make_session_manager(self, hasher: TokenHasher, ttl: float) -> SessionManager:
        return SessionManager(hasher, ttl=ttl)

    @property
    def session_manager(self) -> SessionManager:
        """The session manager for request lifecycle tracking."""
        return self._session_manager

    def resolve_native_obj_keys(
        self,
        key: IPCCacheServerKey,
        object_group_ids: list[int],
        token_hasher: TokenHasher,
        engine_id: str | None = None,
    ) -> "list[ObjectKeyBatch] | None":
        """Resolve supported aligned worker requests without Python keys."""
        if not key.chunk_hashes or not self.storage_manager.native_request_l1():
            return None
        check_chunk_hash_key(self, key)
        registration = self.layout_desc_registry.require_registration(
            key.model_name, key.world_size, engine_id
        )
        chunk_size = token_hasher.chunk_size
        if (
            key.start < 0
            or key.start % chunk_size
            or key.end < key.start
            or key.end % chunk_size
        ):
            return None
        if key.worker_id is None:
            raise ValueError("Must resolve keys with worker_id != None")
        session = self.session_manager.get_or_create(key.request_id, token_hasher)
        hashes = session.ingest_packed_hashes(key)
        if session.lookup_ipc_key is None:
            session.lookup_ipc_key = key.no_worker_id_version()
            session.lookup_layout = registration
        shard = registration.shard_replication_desc
        return [
            ipc_key_to_native_batch(
                key,
                hashes,
                key.start // chunk_size,
                key.end // chunk_size,
                gid,
                list(
                    _lookup_kv_ranks(key, shard.tp_replicas(gid), shard.dcp_shards(gid))
                ),
            )
            for gid in object_group_ids
        ]


class InlineContext(MPCacheServerContext):
    """Single-pool inline reads use the positions reserved by LOOKUP."""

    def inline_capture(
        self, key: IPCCacheServerKey, hasher: TokenHasher, engine_id: str | None
    ) -> NativeReadCapture | None:
        session = self.session_manager.get(key.request_id)
        capture = session.get_native_read() if session is not None else None
        if session is None or capture is None:
            return None
        check_chunk_hash_key(self, key)
        registration = self.layout_desc_registry.require_registration(
            key.model_name, key.world_size, engine_id
        )
        size = hasher.chunk_size
        if (
            session.lookup_layout is not registration
            or session.hasher is not hasher
            or key.worker_id != 0
            or key.start % size
            or key.end % size
        ):
            raise InvalidRequestError("RETRIEVE does not match the native layout")
        start = key.start // size
        hashes = session.inline_hashes(key)
        # Reuse the original batch and its resident-slot hints. When tags,
        # ranks or a narrower range may differ, check the complete identities.
        original = capture.lookup_key
        if (
            key.request_configs is None
            and original.request_configs is None
            and key.model_name == original.model_name
            and key.cache_salt == original.cache_salt
            and key.world_size == original.world_size
            and start == capture.start_chunk
            and key.end // size - start == len(capture.batch)
            and hashes == capture.packed
        ):
            return capture
        batch = ipc_key_to_native_batch(
            key, hashes, start, key.end // size, 0, _lookup_kv_ranks(key, 1, 1)
        )
        source = capture.inline_source
        if source is None or not source[start : key.end // size].matches(batch):
            raise InvalidRequestError("RETRIEVE does not match the native lookup")
        return capture
