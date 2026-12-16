# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust utils."""

# Standard
from collections.abc import Callable, Mapping

# First Party
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    get_type_name_for_config,
)
from lmcache.v1.distributed.storage_controllers.utils import _K


def resolve_l1_affinity(
    adapter_config: L2AdapterConfigBase,
    l1_managers: Mapping[_K, L1ManagerInterface],
    *,
    select_index: Callable[[list[tuple[str, str]], list[tuple[str, str]]], int | None]
    | None = None,
) -> _K:
    """Pick the L1 manager whose buffers an L2 adapter uses.

    Args:
        adapter_config: The L2 adapter's configuration.
        l1_managers: The L1 managers by key, in write-placement order.
        select_index: Optional planner over wanted and available tag pairs.

    Returns:
        The key of the first L1 manager, in placement order, whose memory
        tags equal the adapter's most preferred wanted L1 tags that any
        manager has.

    Raises:
        ValueError: If no L1 manager has any of the wanted memory tags.

    Note:
        **Pure**: the same adapter config and managers always pick the same
        L1 manager.
    """
    wanted = adapter_config.get_wanted_l1_memory_tags()
    available = [m.get_memory_tags() for m in l1_managers.values()]
    if select_index is None:
        for tags in wanted:
            for key, candidate in zip(l1_managers, available, strict=True):
                if candidate == tags:
                    return key
    else:
        index = select_index(
            [(t.segment.value, t.residency.value) for t in wanted],
            [(t.segment.value, t.residency.value) for t in available],
        )
        if index is not None:
            return list(l1_managers)[index]
    raise ValueError(
        f"No L1 has the memory tags wanted by L2 adapter "
        f"{get_type_name_for_config(adapter_config)!r}: wanted "
        f"{[f'{t.segment.value}/{t.residency.value}' for t in wanted]}, "
        f"L1s have {[f'{t.segment.value}/{t.residency.value}' for t in available]}"
    )
