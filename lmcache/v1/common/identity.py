# SPDX-License-Identifier: Apache-2.0
"""Identity fields shared by object keys and the gRPC wire messages.

They live in ``common`` because ``transport`` ships in the client wheel and
must not import the server-side ``distributed`` package.
"""

# Standard
from collections.abc import Mapping
from copyreg import _slotnames  # type: ignore[attr-defined, unused-ignore]
from dataclasses import dataclass, field
from functools import cached_property

# First Party
from lmcache.v1.common.frozen_dict import freeze_dict

try:
    # First Party
    import lmcache.v1.common._rust_core as _rust_core
except ModuleNotFoundError as exc:
    if exc.name != "lmcache.v1.common._rust_core":
        raise
    # The standalone client and CLI do not include this extension.
    _rust_core = None


def validate_identity_tags(tags: Mapping[str, str]) -> None:
    """Validate identity tag names and values."""
    for name, value in tags.items():
        if not isinstance(name, str) or not name or not isinstance(value, str):
            raise ValueError("tags require non-empty string names and string values")


def identity_tags_match(
    stored_tags: Mapping[str, str],
    query_tags: Mapping[str, str],
    *,
    optional_tags: frozenset[str] = frozenset(),
) -> bool:
    """Compare stored identity tags with a query.

    Args:
        stored_tags: Tags from an existing object key.
        query_tags: Tags specified by the query.
        optional_tags: Tag names whose stored values can be ignored when the
            name is absent from the query.

    Returns:
        Whether the tags match exactly after ignoring those stored values.
    """
    ignored_tags = optional_tags.difference(query_tags)
    if not ignored_tags:
        return stored_tags == query_tags
    return {
        name: value for name, value in stored_tags.items() if name not in ignored_tags
    } == query_tags


def _use_rust_equality(cls: type["ObjectKeyIdentity"]) -> type["ObjectKeyIdentity"]:
    """Use Rust equality when both identities have native representations."""
    dataclass_eq = cls.__eq__

    def __eq__(self: object, other: object) -> bool:
        if (
            _rust_core is not None
            and type(self) is ObjectKeyIdentity
            and type(other) is ObjectKeyIdentity
        ):
            left, right = self._rust_identity, other._rust_identity
            if left is not None and right is not None:
                return left == right
        return dataclass_eq(self, other)

    cls.__eq__ = __eq__  # type: ignore[method-assign]
    return cls


@_use_rust_equality
@dataclass(frozen=True)
class ObjectKeyIdentity:
    """Matching fields shared by local objects and internal wire messages."""

    chunk_hash: bytes
    kv_rank: int
    model_name: str
    object_group_id: int = 0
    cache_salt: str = ""
    tags: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "@" in self.model_name:
            raise ValueError("model_name must not contain '@'")
        if self.object_group_id < 0:
            raise ValueError("object_group_id must be >= 0")
        if any(char in self.cache_salt for char in "@/\\\x00"):
            raise ValueError("cache_salt must not contain '@', '/', '\\' or NUL")
        if len(self.cache_salt) > 128:
            raise ValueError("cache_salt exceeds max length 128")
        validate_identity_tags(self.tags)
        object.__setattr__(self, "tags", freeze_dict(self.tags, sort_keys=True))

    def _fields(self) -> tuple[bytes, int, str, int, str, Mapping[str, str]]:
        return (
            self.chunk_hash,
            self.kv_rank,
            self.model_name,
            self.object_group_id,
            self.cache_salt,
            self.tags,
        )

    @cached_property
    def _rust_identity(self) -> object | None:
        chunk_hash, rank, model, group, salt, tags = self._fields()
        # Python subclasses may customize equality and hashing.
        if (
            _rust_core is None
            or type(chunk_hash) is not bytes
            or type(rank) is not int
            or type(model) is not str
            or type(group) is not int
            or type(salt) is not str
            or any(type(k) is not str or type(v) is not str for k, v in tags.items())
        ):
            return None
        return _rust_core.ObjectKeyIdentity(
            chunk_hash, rank, model, group, salt, dict(tags)
        )

    def __getstate__(
        self,
    ) -> dict[str, object] | tuple[dict[str, object] | None, dict[str, object]]:
        """Keep the cached Rust value out of the Python pickle state."""
        state = vars(self).copy()
        state.pop("_rust_identity", None)

        # Use pickle's slot discovery, including inherited and mangled names.
        slots: dict[str, object] = {}
        for name in _slotnames(type(self)) or ():
            try:
                slots[name] = getattr(self, name)
            except AttributeError:
                continue
        if slots:
            return state or None, slots
        return state
