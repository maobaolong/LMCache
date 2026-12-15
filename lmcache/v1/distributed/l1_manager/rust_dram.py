# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust L1 for the distributed DRAM factory."""

# First Party
from lmcache.v1.distributed.config import DRAML1ManagerConfig
from lmcache.v1.distributed.l1_manager.prototype_rust import (
    RustTransferBatch as RustTransferBatch,
)
from lmcache.v1.distributed.l1_manager.prototype_rust import (
    _NativeManager,
)


class RustDramL1Manager(_NativeManager):
    """Use configured TTLs, eviction implementation and DRAM layout."""

    _config: DRAML1ManagerConfig

    def __init__(self, config: DRAML1ManagerConfig) -> None:
        config.validate_implementation()
        super().__init__(config)

    @property
    def config(self) -> DRAML1ManagerConfig:
        return self._config
