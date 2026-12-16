# SPDX-License-Identifier: Apache-2.0

# Standard
from collections.abc import Sequence
from typing import TYPE_CHECKING
import abc

# First Party
from lmcache.v1.distributed.api import _get_object_identity_tags
from lmcache.v1.memory_management import MemoryObj

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey
    from lmcache.v1.distributed._rust_core import ObjectKeyBatch


class HostMemoryBatch(Sequence[MemoryObj | None]):
    """Retained allocations in local pinned memory, with compatible object access."""

    @abc.abstractmethod
    def host_regions(self) -> list[tuple[int, int, int] | None]:
        """Return address, pool offset and logical byte count for each allocation."""
        raise NotImplementedError


def ipc_key_to_native_batch(
    ipc_key: "IPCCacheServerKey",
    packed: bytes,
    start_chunk: int,
    end_chunk: int,
    object_group_id: int,
    kv_ranks: list[int],
) -> "ObjectKeyBatch":
    """Decode one wire key grid using the same identity fields as Python keys."""
    # First Party
    from lmcache.v1.common.custom_types import CHUNK_HASH_BYTES
    from lmcache.v1.distributed._rust_core import ObjectKeyBatch

    return ObjectKeyBatch.from_packed(
        packed,
        CHUNK_HASH_BYTES,
        start_chunk,
        end_chunk,
        kv_ranks,
        ipc_key.model_name,
        object_group_id,
        ipc_key.cache_salt,
        _get_object_identity_tags(ipc_key.request_configs, None),
    )
