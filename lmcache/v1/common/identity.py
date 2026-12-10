# SPDX-License-Identifier: Apache-2.0
"""Identity fields shared by object keys and the gRPC wire messages.

They live in ``common`` because ``transport`` ships in the client wheel and
must not import the server-side ``distributed`` package.
"""

# Standard
from collections.abc import Mapping
from copyreg import _slotnames  # type: ignore[attr-defined, unused-ignore]
from dataclasses import FrozenInstanceError, dataclass, field
from inspect import getattr_static
from types import MemberDescriptorType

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
    """Reuse the native identity for equality and the Python-compatible hash."""
    dataclass_eq = cls.__eq__
    dataclass_hash = cls.__hash__

    def __eq__(self: object, other: object) -> bool:
        if (
            _rust_core is not None
            and type(self) is ObjectKeyIdentity
            and type(other) is ObjectKeyIdentity
        ):
            left = self.native_handle()
            right = other.native_handle()
            if left is not None and right is not None:
                return left == right
        return dataclass_eq(self, other)

    def __hash__(self: object) -> int:
        if type(self) is ObjectKeyIdentity:
            native = self.native_handle()
            if native is not None:
                return hash(native)
        return dataclass_hash(self)

    cls.__eq__ = __eq__  # type: ignore[method-assign]
    cls.__hash__ = __hash__  # type: ignore[method-assign]
    return cls


_IDENTITY_FIELDS = (
    "chunk_hash",
    "kv_rank",
    "model_name",
    "object_group_id",
    "cache_salt",
    "tags",
)


class _SlotWithDefault:
    """Expose the field default on the class and delegate instance access."""

    def __init__(self, slot: MemberDescriptorType, default: object) -> None:
        self._slot = slot
        self._default = default

    def __get__(
        self, instance: object | None, owner: type[object] | None = None
    ) -> object:
        if instance is None:
            return self._default
        return self._slot.__get__(instance, owner)

    def __set__(self, instance: object, value: object) -> None:
        self._slot.__set__(instance, value)

    def __delete__(self, instance: object) -> None:
        self._slot.__delete__(instance)


def _bind_frozen_attribute_methods(
    cls: type["ObjectKeyIdentity"],
) -> type["ObjectKeyIdentity"]:
    """Restore frozen methods and class-level defaults after slots=True."""
    for name in ("object_group_id", "cache_salt"):
        slot = vars(cls)[name]
        default = cls.__dataclass_fields__[name].default
        setattr(cls, name, _SlotWithDefault(slot, default))

    def __setattr__(self: "ObjectKeyIdentity", name: str, value: object) -> None:
        if type(self) is cls or name in _IDENTITY_FIELDS:
            raise FrozenInstanceError(f"cannot assign to field {name!r}")
        super(cls, self).__setattr__(name, value)

    def __delattr__(self: "ObjectKeyIdentity", name: str) -> None:
        if type(self) is cls or name in _IDENTITY_FIELDS:
            raise FrozenInstanceError(f"cannot delete field {name!r}")
        super(cls, self).__delattr__(name)

    cls.__setattr__ = __setattr__  # type: ignore[method-assign, assignment]
    cls.__delattr__ = __delattr__  # type: ignore[method-assign, assignment]
    return cls


class _IdentityStorage:
    # Preserve instance dictionaries for existing subclasses and pickle state.
    __slots__ = ("__dict__", "__weakref__", "__rust_identity")

    __rust_identity: object


@_use_rust_equality
@_bind_frozen_attribute_methods
@dataclass(frozen=True, slots=True)
class ObjectKeyIdentity(_IdentityStorage):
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
        self._move_to_rust()

    def _fields(self) -> tuple[bytes, int, str, int, str, Mapping[str, str]]:
        return (
            self.chunk_hash,
            self.kv_rank,
            self.model_name,
            self.object_group_id,
            self.cache_salt,
            self.tags,
        )

    def _move_to_rust(self) -> None:
        if _rust_core is None or type(self) is not ObjectKeyIdentity:
            return
        fields = self._fields()
        chunk_hash, rank, model, group, salt, tags = fields
        # Python subclasses may customize equality and hashing.
        if (
            type(chunk_hash) is not bytes
            or type(rank) is not int
            or type(model) is not str
            or type(group) is not int
            or type(salt) is not str
            or any(type(k) is not str or type(v) is not str for k, v in tags.items())
        ):
            return
        native = _rust_core.ObjectKeyIdentity.from_fields(fields)
        object.__setattr__(self, "_IdentityStorage__rust_identity", native)
        for name in _IDENTITY_FIELDS:
            object.__delattr__(self, name)

    def native_handle(self) -> object | None:
        """Return the native identity if it can be used by a Rust index."""
        return getattr(self, "_IdentityStorage__rust_identity", None)

    def __getattr__(self, name: str) -> object:
        """Read the original Python fields after their slots are cleared."""
        if name in _IDENTITY_FIELDS:
            native = self.native_handle()
            if native is not None:
                return getattr(native, name)
        raise AttributeError(name)

    def __getstate__(
        self,
    ) -> dict[str, object] | tuple[dict[str, object] | None, dict[str, object]]:
        """Return the existing dictionary and subclass slots for pickle."""
        cls = type(self)
        state = vars(self).copy()

        # Use pickle's slot discovery, including inherited and mangled names.
        slots: dict[str, object] = {}
        for name in _slotnames(cls) or ():
            if name == "_IdentityStorage__rust_identity":
                continue
            if name in _IDENTITY_FIELDS:
                descriptor = getattr_static(cls, name, None)
                if (
                    not isinstance(descriptor, MemberDescriptorType)
                    or descriptor.__objclass__ is ObjectKeyIdentity
                ):
                    continue
            try:
                slots[name] = getattr(self, name)
            except AttributeError:
                continue
        for name in _IDENTITY_FIELDS:
            base_slot = vars(ObjectKeyIdentity)[name]
            descriptor = getattr_static(cls, name)
            if (
                isinstance(descriptor, MemberDescriptorType)
                and descriptor is not base_slot
            ):
                continue
            try:
                value = base_slot.__get__(self)
            except AttributeError:
                if cls is ObjectKeyIdentity:
                    state[name] = getattr(self, name)
            else:
                if descriptor is base_slot:
                    state[name] = value
                else:
                    slots[name] = value
        if slots:
            return state or None, slots
        return state

    def __setstate__(
        self,
        state: dict[str, object] | tuple[dict[str, object] | None, dict[str, object]],
    ) -> None:
        """Restore the Python pickle state before moving eligible fields to Rust."""
        attributes, slots = state if isinstance(state, tuple) else (state, {})
        dictionary = (attributes or {}).copy()
        cls = type(self)
        for name in _IDENTITY_FIELDS:
            base_slot = vars(ObjectKeyIdentity)[name]
            if (
                name in dictionary
                and name not in slots
                and getattr_static(cls, name) is base_slot
            ):
                base_slot.__set__(self, dictionary.pop(name))
        vars(self).update(dictionary)
        for name, value in slots.items():
            if name in _IDENTITY_FIELDS:
                descriptor = getattr_static(cls, name)
                if not isinstance(descriptor, MemberDescriptorType):
                    descriptor = vars(ObjectKeyIdentity)[name]
                descriptor.__set__(self, value)
            else:
                object.__setattr__(self, name, value)
        self._move_to_rust()
