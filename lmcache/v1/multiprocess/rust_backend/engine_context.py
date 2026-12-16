# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust engine context."""

# Standard
from typing import TYPE_CHECKING

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import _lookup_kv_ranks
from lmcache.v1.distributed.config import UNFULL_CHUNK_L1_TAG
from lmcache.v1.distributed.rust_backend.api import ipc_key_to_native_batch
from lmcache.v1.distributed.rust_backend.config import StorageManagerConfig
from lmcache.v1.distributed.rust_backend.storage_manager import StorageManager
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
)
from lmcache.v1.multiprocess.engine_context import (
    MPCacheServerContext as _BaseMPCacheServerContext,
)
from lmcache.v1.multiprocess.engine_context import (
    ShmPoolInfo,
    check_chunk_hash_key,
    logger,
)
from lmcache.v1.multiprocess.rust_backend.session import SessionManager

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed._rust_core import ObjectKeyBatch


class MPCacheServerContext(_BaseMPCacheServerContext):
    _storage_manager: StorageManager
    _session_manager: SessionManager

    def __init__(
        self,
        storage_manager_config: StorageManagerConfig,
        chunk_size: int = 256,
        hash_algorithm: str = "blake3",
        separate_object_groups: bool = True,
        full_sw_kv: bool = False,
        null_block_id: int = 0,
        session_ttl_seconds: float = SessionManager.DEFAULT_SESSION_TTL,
        requires_global_chunk_size: bool = False,
    ) -> None:
        self._default_chunk_size = chunk_size
        self._null_block_id = null_block_id
        self._hash_algorithm = hash_algorithm
        self._requires_global_chunk_size = requires_global_chunk_size
        self._separate_object_groups = separate_object_groups
        self._full_sw_kv = full_sw_kv

        self.shm_pool_info: ShmPoolInfo = self._compute_shm_pool_info(
            storage_manager_config
        )
        self._storage_manager = StorageManager(storage_manager_config)
        self._stores_unfull_chunks = any(
            m.config.tag == UNFULL_CHUNK_L1_TAG
            for m in self._storage_manager.l1_managers()
        )
        if not self._stores_unfull_chunks:
            logger.info(
                "No unfull-chunk L1 (--unfull-chunk-l1-size-gb 0): "
                "unfull chunks are not stored"
            )
        self._default_token_hasher = TokenHasher(
            chunk_size=chunk_size, hash_algorithm=hash_algorithm
        )
        self._session_manager = SessionManager(
            self._default_token_hasher, ttl=session_ttl_seconds
        )
        self._event_bus = get_event_bus()
        self._layout_desc_registry = LayoutDescRegistry()

    @property
    def storage_manager(self) -> StorageManager:
        """The storage manager instance."""
        return self._storage_manager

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
