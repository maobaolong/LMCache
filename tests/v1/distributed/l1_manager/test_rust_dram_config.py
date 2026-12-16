# SPDX-License-Identifier: Apache-2.0
"""Construct either DRAM implementation from the optional parser."""

# Standard
import json

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
from lmcache.v1.distributed.l1_manager.rust_dram import RustDramL1Manager
from lmcache.v1.distributed.rust_backend.config import parse_args
from lmcache.v1.distributed.rust_backend.factory import create_l1_manager


@pytest.mark.parametrize("implementation", ["python", "rust"])
def test_pool_choice(implementation: str) -> None:
    raw = json.dumps(
        {
            "type": "DRAM",
            "tag": "test",
            "size_gb": 4096 / (1 << 30),
            "use_lazy": False,
            "implementation": implementation,
        }
    )
    config = parse_args(["--eviction-policy", "LRU", "--l1-manager", raw])
    manager = create_l1_manager(config.l1_manager_configs[0])
    try:
        assert isinstance(
            manager, RustDramL1Manager if implementation == "rust" else DramL1Manager
        )
    finally:
        manager.close()
