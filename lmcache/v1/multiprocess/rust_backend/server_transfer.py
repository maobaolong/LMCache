# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust server transfer."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess.modules.server_transfer import (
    InlineTransferStrategy as _BaseInlineTransferStrategy,
)


class InlineTransferStrategy(_BaseInlineTransferStrategy):
    @contextmanager
    def _read_groups(
        self,
        group_keys: list[list[ObjectKey]],
        owners: "dict[ObjectKey, int] | None",
    ) -> Iterator[list[list[torch.Tensor]] | None]:
        """Yield every group's prefetched chunks, or None if any is missing.

        The chunks alias L1 memory and are valid only inside the ``with``
        block, which releases the read locks of all ``group_keys`` on exit.
        """
        group_chunks: list[list[torch.Tensor]] = []
        release_keys: list[ObjectKey] = []
        gid = -1
        try:
            for gid, g_keys in enumerate(group_keys):
                if not g_keys:
                    group_chunks.append([])
                    continue
                with self._storage_manager.read_prefetched_results(
                    g_keys, l1_owners=owners
                ) as memory_objs:
                    if not memory_objs or len(memory_objs) != len(g_keys):
                        break
                release_keys.extend(g_keys)
                # A leased tensor may construct a fresh storage view on access.
                chunks = [
                    tensor.cpu()
                    for obj in memory_objs
                    if (tensor := obj.tensor) is not None
                ]
                if len(chunks) != len(g_keys):
                    break
                group_chunks.append(chunks)
            yield group_chunks if len(group_chunks) == len(group_keys) else None
        finally:
            release_keys += [k for g_keys in group_keys[gid + 1 :] for k in g_keys]
            if release_keys:
                self._storage_manager.finish_read_prefetched(
                    release_keys, l1_owners=owners
                )
