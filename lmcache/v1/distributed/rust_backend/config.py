# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust configuration layered over the standard storage parser."""

# Standard
from dataclasses import dataclass, fields
from typing import Literal, cast
import argparse
import json

# First Party
from lmcache.v1.distributed import config as standard
from lmcache.v1.distributed.config import EvictionConfig

L1EvictionImplementation = Literal["python", "queued", "rust"]


@dataclass
class DRAML1ManagerConfig(standard.DRAML1ManagerConfig):
    """Rust pool selection belongs only to this entry point."""

    implementation: Literal["python", "rust"] = "python"
    eviction_implementation: L1EvictionImplementation = "python"

    @classmethod
    def from_dict(
        cls,
        values: dict[str, object],
        defaults: EvictionConfig | None,
        read_ttl: int = 300,
        write_ttl: int = 600,
    ) -> "DRAML1ManagerConfig":
        raw, backend, policy = _split(values)
        base = standard.DRAML1ManagerConfig.from_dict(
            raw, defaults, read_ttl, write_ttl
        )
        return _pool(base, backend, policy)

    @staticmethod
    def _validate_rust_pool(
        use_lazy: bool, shm_name: str, hugepages: bool, mlock: bool
    ) -> None:
        if use_lazy or shm_name or hugepages or mlock:
            raise ValueError(
                "Rust DRAM requires a preallocated private pool without "
                "shared memory, hugepages or mlock"
            )

    def validate_implementation(self) -> None:
        """Check that the DRAM pool and eviction implementations are compatible."""
        self._validate_eviction_implementation()
        if self.implementation == "python":
            return
        if self.implementation != "rust":
            raise ValueError("DRAM implementation must be 'python' or 'rust'")
        memory = self.memory_config
        if self.gds_l1_config is not None or memory.devdax_path:
            raise ValueError("Rust DRAM implementation requires a DRAM pool")
        self._validate_rust_pool(
            memory.use_lazy, memory.shm_name, memory.use_hugepages, memory.mlock
        )

    def _validate_eviction_implementation(self) -> None:
        mode = self.eviction_implementation
        if mode not in ("python", "queued", "rust"):
            raise ValueError("eviction_implementation must be python, queued or rust")
        if mode != "python" and self.implementation != "rust":
            raise ValueError("Native eviction state requires a Rust DRAM pool")
        if mode == "rust" and (
            self.eviction is None or self.eviction.eviction_policy != "LRU"
        ):
            raise ValueError(
                "Rust eviction implementation requires eviction_policy LRU"
            )


def _pool(
    base: standard.DRAML1ManagerConfig, backend: str, policy: str
) -> DRAML1ManagerConfig:
    pool = DRAML1ManagerConfig(**vars(base))
    pool.implementation = cast(Literal["python", "rust"], backend)
    pool.eviction_implementation = cast(L1EvictionImplementation, policy)
    pool.validate_implementation()
    return pool


def _split(values: dict[str, object]) -> tuple[dict[str, object], str, str]:
    raw = values.copy()
    backend = raw.pop("implementation", "python")
    policy = raw.pop("eviction_implementation", "python")
    if not isinstance(backend, str) or backend not in ("python", "rust"):
        raise ValueError("DRAM implementation must be 'python' or 'rust'")
    if not isinstance(policy, str):
        raise ValueError("eviction_implementation must be python, queued or rust")
    if backend == "rust":
        raw.setdefault("use_lazy", False)
        if any(raw.get(k) for k in ("use_lazy", "shm_name", "use_hugepages", "mlock")):
            raise ValueError(
                "Rust DRAM requires a preallocated private pool without "
                "shared memory, hugepages or mlock"
            )
    return raw, backend, policy


ControllerImplementation = Literal["python", "rust-state", "rust"]


@dataclass
class StorageManagerConfig(standard.StorageManagerConfig):
    controller_implementation: ControllerImplementation = "python"
    storage_implementation: Literal["python", "rust"] = "python"
    native_request_keys: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.controller_implementation not in ("python", "rust-state", "rust"):
            raise ValueError("Unknown storage controller implementation")
        if self.storage_implementation not in ("python", "rust"):
            raise ValueError("Unknown storage manager implementation")


def get_arg_parser() -> argparse.ArgumentParser:
    parser = standard.get_arg_parser()
    parser.add_argument(
        "--storage-controllers",
        choices=("python", "rust-state", "rust"),
        default="python",
    )
    parser.add_argument(
        "--storage-manager", choices=("python", "rust"), default="python"
    )
    parser.add_argument("--native-request-keys", action="store_true")

    return parser


def parse_args_to_config(args: argparse.Namespace) -> StorageManagerConfig:
    """Let the original parser validate all standard flags and cross-pool rules."""
    clean = argparse.Namespace(**vars(args))
    pools = {}
    clean.l1_manager = []
    for index, raw in enumerate(getattr(args, "l1_manager", []) or []):
        settings = json.loads(raw)
        if isinstance(settings, dict) and settings.get("type") == "DRAM":
            spec, backend, policy = _split(settings)
            raw = json.dumps(spec)
            pools[index] = (backend, policy)
        clean.l1_manager.append(raw)
    config = standard.parse_args_to_config(clean)
    managers = list(config.l1_manager_configs)
    for index, (backend, policy) in pools.items():
        pool = managers[index]
        if not isinstance(pool, standard.DRAML1ManagerConfig):
            raise ValueError("DRAM pool required")
        managers[index] = _pool(pool, backend, policy)
    return StorageManagerConfig(
        **{
            **{f.name: getattr(config, f.name) for f in fields(config) if f.init},
            "l1_manager_configs": managers,
            "l1_manager_config": managers[0],
            "controller_implementation": args.storage_controllers,
            "storage_implementation": args.storage_manager,
            "native_request_keys": args.native_request_keys,
        }
    )


def parse_args(args: list[str] | None = None) -> StorageManagerConfig:
    return parse_args_to_config(get_arg_parser().parse_args(args))
