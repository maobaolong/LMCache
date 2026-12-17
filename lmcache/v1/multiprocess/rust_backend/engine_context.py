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
from lmcache.v1.multiprocess.rust_backend.session import SessionManager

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
