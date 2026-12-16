# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust direct copy."""

# Standard
from typing import Any, Sequence

# First Party
from lmcache import device_ops
from lmcache.v1.common.attn_window import recalculate_blocks_to_skip
from lmcache.v1.distributed.rust_backend.api import HostMemoryBatch
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.planning import resolve_chunk_range
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (
    LazyMemoryAllocator,
)
import lmcache.lmcache_native as lmcache_native


def _direct_copy_region(obj: MemoryObj | None) -> tuple[int, int, int] | None:
    if obj is None:
        return None
    if obj.raw_tensor is None:
        raise ValueError(
            "memory_obj.raw_tensor is None; ensure the MemoryObj has been allocated."
        )
    return obj.data_ptr, obj.meta.address, obj.get_size()


def run_direct_transfer(
    cache_context: BaseCacheContext,
    block_ids_host: Sequence[Sequence[int]],
    memory_objs: Sequence[MemoryObj | None],
    object_group_id: int,
    skip_first_n_tokens: int,
    direction: "lmcache_native.TransferDirection",
    *,
    chunk_range: tuple[int, int] | None = None,
) -> None:
    """Plan and execute one object group's transfer through the copy engine.

    Direct-copy counterpart of :func:`run_object_group_transfer_plan`: the
    same window skip / ``skip_first_n_tokens`` logic, but instead of staging
    each chunk through the GPU temp buffer and launching the block transfer
    kernel, each (kv plane, block) of a chunk is copied straight between the
    pinned host object and the paged buffer (``execute_direct_copy_transfer``,
    single GIL release for the whole group): one 2-D copy over all layers when
    the kernel group's layers sit at a constant pitch (vLLM's block-outermost
    layouts), else one ``cudaMemcpyBatchAsync`` entry per layer.

    The caller must have checked :func:`batch_memcpy_available` and
    :func:`direct_transfer_supported`.

    Args:
        cache_context: The GPU cache context containing the KV cache information.
        block_ids_host: Downsampled host block ids, indexed by kernel group,
            ``blocks_per_window`` entries per chunk.
        memory_objs: The MemoryObj instances to copy. None entries are only
            valid for D2H (the chunk is skipped); H2D raises.
        object_group_id: Index of the object group being copied.
        skip_first_n_tokens: Tokens to skip writing at the start of the range.
        direction: H2D (retrieve) or D2H (store).
        chunk_range: ``[start, end)`` chunks to move; None means all.

    Raises:
        ValueError: If a None entry is found in memory_objs when direction is
            H2D, or if an object has not been allocated.
    """
    lmcache_chunk_size = cache_context.lmcache_tokens_per_chunk
    kv_groups_manager = cache_context.kv_layer_groups_manager
    object_group = kv_groups_manager.object_groups[object_group_id]
    kernel_group_ids = object_group.kernel_group_indices
    is_h2d = direction == lmcache_native.TransferDirection.H2D

    group_specs: list[Any] = []
    blocks_per_chunk_by_kg: list[int] = []
    blocks_per_window_by_kg: list[int] = []
    for kernel_group_id in kernel_group_ids:
        blocks_per_chunk = cache_context.calculate_num_blocks(
            lmcache_chunk_size, kernel_group_id
        )
        tokens_per_window = min(
            lmcache_chunk_size,
            kv_groups_manager.get_subchunk_sw_size_tokens(kernel_group_id),
        )
        blocks_per_window = cache_context.calculate_num_blocks(
            tokens_per_window, kernel_group_id
        )
        blocks_per_chunk_by_kg.append(blocks_per_chunk)
        blocks_per_window_by_kg.append(blocks_per_window)
        group_specs.append(
            device_ops.DirectCopyGroupSpec(
                cache_context.get_kernel_group_kv_pointer_list(kernel_group_id),
                cache_context.get_shape_desc(kernel_group_id),
                cache_context.get_engine_kv_format(kernel_group_id),
                cache_context.get_slots_per_chunk_in_sw(kernel_group_id),
                cache_context.get_kernel_group_offset_in_object(
                    object_group_id, kernel_group_id
                ),
                list(block_ids_host[kernel_group_id]),
            )
        )

    attn_desc = kv_groups_manager.get_attn_desc()
    num_objects_to_skip = 0
    if not attn_desc.is_full_attention(object_group_id) and is_h2d:
        sw_size_chunks = attn_desc.num_chunks_in_sw[object_group_id]
        num_objects_to_skip = max(0, len(memory_objs) - sw_size_chunks)

    objects: list[Any] = []
    start_chunk, end_chunk = resolve_chunk_range(
        len(memory_objs), chunk_range, num_objects_to_skip
    )
    regions = (
        memory_objs.host_regions() if isinstance(memory_objs, HostMemoryBatch) else None
    )
    for chunk_idx in range(start_chunk, end_chunk):
        region = (
            regions[chunk_idx]
            if regions is not None
            else _direct_copy_region(memory_objs[chunk_idx])
        )
        if region is None:
            if is_h2d:
                raise ValueError(
                    f"MemoryObj is None for chunk {chunk_idx}, cannot perform H2D copy"
                )
            continue
        address, offset, size = region
        chunk_start_token = chunk_idx * lmcache_chunk_size
        chunk_end_token = chunk_start_token + lmcache_chunk_size
        effective_start = max(chunk_start_token, skip_first_n_tokens)
        if effective_start >= chunk_end_token:
            continue
        skip_tokens_in_chunk = effective_start - chunk_start_token

        skip_blocks: list[int] = []
        for position, kernel_group_id in enumerate(kernel_group_ids):
            orig_skip_blocks = cache_context.calculate_num_blocks(
                skip_tokens_in_chunk, kernel_group_id
            )
            skip_blocks.append(
                recalculate_blocks_to_skip(
                    blocks_per_chunk_by_kg[position],
                    blocks_per_window_by_kg[position],
                    orig_skip_blocks,
                )
            )
        objects.append(
            device_ops.DirectCopyObject(
                address,
                offset,
                size,
                chunk_idx,
                skip_blocks,
            )
        )

    if not objects:
        return

    device_ops.execute_direct_copy_transfer(
        direction,
        cache_context.device,
        LazyMemoryAllocator.PIN_CHUNK_SIZE,
        group_specs,
        objects,
    )
