# SPDX-License-Identifier: Apache-2.0
"""Typed object identities preserve the existing construction contracts."""

# Standard
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import ModuleType
import pickle  # noqa: TID251
import subprocess
import sys

# Third Party
import msgspec
import pytest

# First Party
from lmcache.v1.common.identity import identity_tags_match
from lmcache.v1.distributed.api import ObjectKey, ObjectKeyIdentity
from lmcache.v1.transport.grpc._proto_gen import p2p_service_pb2
from lmcache.v1.transport.grpc.proto_codec import compile_request_codec_for_types
from tests.import_utils import lmcache_subprocess_env


@pytest.mark.parametrize(
    ("stored", "query", "optional_tags", "matches"),
    [
        ({"variant": "a"}, {}, frozenset(), False),
        ({"variant": "a"}, {}, frozenset({"variant"}), True),
        ({}, {}, frozenset({"variant"}), True),
        ({"variant": "a"}, {"variant": "a"}, frozenset({"variant"}), True),
        ({"variant": "b"}, {"variant": "a"}, frozenset({"variant"}), False),
        ({}, {"variant": "a"}, frozenset({"variant"}), False),
        ({"revision": "r1", "variant": "a"}, {}, frozenset({"variant"}), False),
    ],
)
def test_identity_tags_match(
    stored: dict[str, str],
    query: dict[str, str],
    optional_tags: frozenset[str],
    matches: bool,
) -> None:
    assert identity_tags_match(stored, query, optional_tags=optional_tags) is matches


def test_existing_constructors_share_one_identity() -> None:
    identity = ObjectKeyIdentity(
        chunk_hash=b"chunk",
        model_name="model",
        kv_rank=7,
        object_group_id=3,
        cache_salt="tenant",
    )
    positional = ObjectKey(b"chunk", "model", 7, 3, "tenant")
    keyword = ObjectKey(
        chunk_hash=b"chunk",
        model_name="model",
        kv_rank=7,
        object_group_id=3,
        cache_salt="tenant",
    )
    typed = ObjectKey(identity=identity)
    assert positional == keyword == typed
    assert len({positional, keyword, typed}) == 1
    assert positional.identity == identity


def test_existing_flat_replacements_preserve_other_fields() -> None:
    key = ObjectKey(b"chunk", "model", 7, 3, "tenant")
    replace_key = replace
    updated = replace_key(key, object_group_id=0, cache_salt="")
    assert updated == ObjectKey(b"chunk", "model", 7)
    assert key.object_group_id == 3 and key.cache_salt == "tenant"
    assert replace_key(key, chunk_hash=b"other") == ObjectKey(
        b"other", "model", 7, 3, "tenant"
    )
    assert replace_key(key, model_name="other", kv_rank=0) == ObjectKey(
        b"chunk", "other", 0, 3, "tenant"
    )


@pytest.mark.parametrize("codec", [msgspec.json, msgspec.msgpack])
def test_structural_roundtrip_preserves_identity(codec: ModuleType) -> None:
    key = ObjectKey(b"chunk", "model", 7, 3, "tenant")
    recovered = codec.decode(codec.encode(key), type=ObjectKey)
    assert recovered == key
    assert recovered.identity == key.identity
    assert hash(recovered) == hash(key)


def test_existing_field_validation_is_preserved() -> None:
    with pytest.raises(ValueError, match="object_group_id"):
        ObjectKey(b"chunk", "model", 0, object_group_id=-1)
    with pytest.raises(ValueError, match="cache_salt"):
        ObjectKey(b"chunk", "model", 0, cache_salt="bad/salt")


@pytest.mark.parametrize(
    "derive",
    [
        lambda key: replace(key, object_group_id=0),
        lambda key: replace(key, identity=replace(key.identity, object_group_id=0)),
        lambda key: ObjectKey(identity=key.identity, object_group_id=0),
    ],
    ids=["replace-key", "replace-identity", "identity-override"],
)
def test_keys_derived_after_hashing_hash_by_their_own_identity(
    derive: Callable[[ObjectKey], ObjectKey],
) -> None:
    key = ObjectKey(b"chunk", "model", 7, 3, "tenant", tags={"tenant": "a"})
    hash(key)
    derived = derive(key)
    expected = ObjectKey(b"chunk", "model", 7, 0, "tenant", tags={"tenant": "a"})
    assert derived == expected
    assert hash(derived) == hash(expected)
    assert derived not in {key: None}


def test_extra_attributes_do_not_affect_hash_or_equality() -> None:
    plain = ObjectKey(b"chunk", "model", 7)
    enriched = ObjectKey(b"chunk", "model", 7, extra_attributes={"request": "r1"})
    hash(plain)
    assert enriched == plain
    assert hash(enriched) == hash(plain)
    assert replace(plain, extra_attributes={"request": "r2"}) in {enriched}


@pytest.mark.parametrize(
    "encode",
    [msgspec.msgpack.encode, msgspec.json.encode],
    ids=["msgpack", "json"],
)
def test_encoding_is_independent_of_prior_hashing(
    encode: Callable[[ObjectKey], bytes],
) -> None:
    hashed = ObjectKey(b"chunk", "model", 7, extra_attributes={"request": "r1"})
    hash(hashed)
    fresh = ObjectKey(b"chunk", "model", 7, extra_attributes={"request": "r1"})
    assert encode(hashed) == encode(fresh)


@pytest.mark.parametrize("codec", [msgspec.json, msgspec.msgpack])
def test_decoded_key_lists_find_the_original_keys(codec: ModuleType) -> None:
    keys = [ObjectKey(bytes([i]), "model", 7, tags={"tenant": "a"}) for i in range(4)]
    slots = {key: index for index, key in enumerate(keys)}
    decoded = codec.decode(codec.encode(keys), type=list[ObjectKey])
    assert [slots[key] for key in decoded] == list(range(4))


def test_grpc_decoded_keys_find_hashed_originals() -> None:
    encode, decode = compile_request_codec_for_types(
        p2p_service_pb2.P2pUnlockObjectsRequest, (list[ObjectKey],)
    )
    keys = [ObjectKey(bytes([i]), "model", 0, tags={"tenant": "a"}) for i in range(4)]
    slots = {key: index for index, key in enumerate(keys)}
    fresh = [ObjectKey(bytes([i]), "model", 0, tags={"tenant": "a"}) for i in range(4)]

    message = encode((keys,), {})
    (decoded,) = decode(message)

    assert message.SerializeToString() == encode((fresh,), {}).SerializeToString()
    assert [slots[key] for key in decoded] == list(range(4))


_PICKLE_HASHED_KEY = """
import pickle, sys
from lmcache.v1.distributed.api import ObjectKey
key = ObjectKey(b"chunk", "model", 7, cache_salt="tenant")
hash(key)
sys.stdout.buffer.write(pickle.dumps(key))
"""


def test_key_pickled_after_hashing_rehashes_in_another_process() -> None:
    # A fixed seed differs from this process's random one, so str and bytes
    # hashes differ between the two processes.
    env = {**lmcache_subprocess_env(), "PYTHONHASHSEED": "1"}
    payload = subprocess.run(
        [sys.executable, "-c", _PICKLE_HASHED_KEY],
        env=env,
        capture_output=True,
        check=True,
    ).stdout
    recovered = pickle.loads(payload)
    fresh = ObjectKey(b"chunk", "model", 7, cache_salt="tenant")
    assert recovered == fresh
    assert recovered in {fresh: None}


class _SlottedIdentity(ObjectKeyIdentity):
    __slots__ = ("label", "_rust_identity")

    label: str
    _rust_identity: str


def test_pickle_preserves_identity_subclass_slots() -> None:
    identity = _SlottedIdentity(b"chunk", 7, "model")
    identity.label = "temporary"
    assert identity.label == "temporary"
    del identity.label
    assert not hasattr(identity, "label")
    identity.label = "populated"
    vars(identity)["label"] = "dictionary value"
    identity._rust_identity = "slotted state"
    vars(identity)["_rust_identity"] = "dictionary state"

    recovered = pickle.loads(pickle.dumps(identity))

    assert isinstance(recovered, _SlottedIdentity)
    assert recovered == identity
    assert recovered.label == "populated"
    assert vars(recovered)["label"] == "dictionary value"
    assert recovered._rust_identity == "slotted state"
    assert vars(recovered)["_rust_identity"] == "dictionary state"


class _DictionaryIdentity(ObjectKeyIdentity):
    _rust_identity: str


def test_pickle_restores_dictionary_only_rust_identity_attribute() -> None:
    identity = _DictionaryIdentity(b"chunk", 7, "model")
    vars(identity)["_rust_identity"] = "legacy dictionary state"

    recovered = pickle.loads(pickle.dumps(identity))

    assert recovered._rust_identity == "legacy dictionary state"
    assert vars(recovered)["_rust_identity"] == "legacy dictionary state"


class _IdentityWithModelNameSlot(ObjectKeyIdentity):
    __slots__ = ("model_name",)

    def __setattr__(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)


def test_pickle_identity_slot_loads_with_dictionary_backed_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = _IdentityWithModelNameSlot(b"chunk", 7, "slotted model")
    vars(identity)["model_name"] = "dictionary model"
    payload = pickle.dumps(identity)

    recovered = pickle.loads(payload)
    assert recovered.model_name == "slotted model"
    assert vars(recovered)["model_name"] == "dictionary model"

    @dataclass(frozen=True)
    class LegacyIdentity:
        model_name: str

    class LegacySlottedIdentity(LegacyIdentity):
        __slots__ = ("model_name",)

        def __setattr__(self, name: str, value: object) -> None:
            object.__setattr__(self, name, value)

    monkeypatch.setattr(
        sys.modules[__name__], "_IdentityWithModelNameSlot", LegacySlottedIdentity
    )
    legacy = pickle.loads(payload)
    assert isinstance(legacy, LegacySlottedIdentity)
    assert legacy.model_name == "slotted model"
    assert vars(legacy)["model_name"] == "dictionary model"


def test_dataclass_subclass_inherits_redeclared_cache_salt_default() -> None:
    @dataclass(frozen=True)
    class IdentityWithInheritedSalt(ObjectKeyIdentity):
        # Dataclasses reads the inherited default through the class descriptor.
        cache_salt: str  # type: ignore[misc]

    identity = IdentityWithInheritedSalt(b"chunk", 7, "model")  # type: ignore[call-arg]
    assert identity.cache_salt == ""
    assert (
        IdentityWithInheritedSalt(b"chunk", 7, "model", cache_salt="tenant").cache_salt
        == "tenant"
    )


@dataclass(frozen=True)
class _IdentityWithDefaultModelName(ObjectKeyIdentity):
    model_name: str = "default"


def test_pickle_preserves_explicit_model_name_with_subclass_default() -> None:
    identity = _IdentityWithDefaultModelName(b"chunk", 7, model_name="custom")

    recovered = pickle.loads(pickle.dumps(identity))

    assert isinstance(recovered, _IdentityWithDefaultModelName)
    assert recovered.model_name == "custom"
    assert recovered == identity


def test_identity_equality_matches_dataclass_for_shared_str_subclass() -> None:
    class NonReflexiveName(str):
        def __eq__(self, other: object) -> bool:
            return False

    @dataclass(frozen=True)
    class ReferenceIdentity:
        model_name: str

    model = NonReflexiveName("model")
    identity = ObjectKeyIdentity(b"chunk", 7, model)
    expected = ReferenceIdentity(model) == ReferenceIdentity(model)

    assert (identity == replace(identity)) is expected


def test_mixed_identity_equality_uses_original_python_operands() -> None:
    pytest.importorskip("lmcache.v1.common._rust_core")
    model = "original model"

    class IdentitySensitiveName(str):
        def __eq__(self, other: object) -> bool:
            return other is model

    native = ObjectKeyIdentity(b"chunk", 7, model)
    python = ObjectKeyIdentity(b"chunk", 7, IdentitySensitiveName(model))

    assert getattr(native, "_IdentityStorage__rust_identity", None) is not None
    assert getattr(python, "_IdentityStorage__rust_identity", None) is None
    assert native == python
    assert python == native


def test_python_identity_uses_exported_rust_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = pytest.importorskip("lmcache.v1.common._rust_core")
    native_identity = native.ObjectKeyIdentity
    comparisons = 0

    class TracedIdentity:
        def __init__(self, fields: tuple[object, ...]) -> None:
            self.identity = native_identity.from_fields(fields)

        @classmethod
        def from_fields(cls, fields: tuple[object, ...]) -> "TracedIdentity":
            return cls(fields)

        def __hash__(self) -> int:
            return hash(self.identity)

        def __getattr__(self, name: str) -> object:
            return getattr(self.identity, name)

        def __eq__(self, other: object) -> bool:
            nonlocal comparisons
            if not isinstance(other, TracedIdentity):
                return NotImplemented
            comparisons += 1
            return self.identity == other.identity

    monkeypatch.setattr(native, "ObjectKeyIdentity", TracedIdentity)
    identity = ObjectKeyIdentity(b"chunk", 2**80, "model\ud800", tags={"tenant": "a"})
    same = replace(identity)
    different = replace(identity, tags={"tenant": "b"})

    assert ObjectKey(identity=identity) == ObjectKey(identity=same)
    assert ObjectKey(identity=identity) != ObjectKey(identity=different)
    assert comparisons == 2
    assert {identity: 1}[same] == 1
    encoded = pickle.dumps(identity)
    assert b"_rust_core" not in encoded
    comparisons_before_unpickle = comparisons
    assert pickle.loads(encoded) == identity
    assert comparisons == comparisons_before_unpickle + 1


def test_native_identity_retains_only_rust_storage() -> None:
    native = pytest.importorskip("lmcache.v1.common._rust_core")
    identity = ObjectKeyIdentity(
        b"chunk", 2**80, "model\ud800", 3, "salt", {"tenant": "a"}
    )
    values = {
        "chunk_hash": b"chunk",
        "kv_rank": 2**80,
        "model_name": "model\ud800",
        "object_group_id": 3,
        "cache_salt": "salt",
        "tags": {"tenant": "a"},
    }
    for instance in (identity, pickle.loads(pickle.dumps(identity))):
        assert type(instance.native_handle()) is native.ObjectKeyIdentity
        for field_name, value in values.items():
            assert getattr(instance, field_name) == value
            # Inspect storage without invoking the public attribute fallback.
            assert field_name not in vars(instance)
            with pytest.raises(AttributeError):
                object.__getattribute__(instance, field_name)


def test_identity_pickle_uses_same_state_with_and_without_rust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = pytest.importorskip("lmcache.v1.common._rust_core")
    identity = ObjectKeyIdentity(b"chunk", 7, "model", 3, "salt", {"tenant": "a"})
    payload = pickle.dumps(identity)

    with monkeypatch.context() as patch:
        patch.setattr("lmcache.v1.common.identity._rust_core", None)
        python_identity = pickle.loads(payload)
        assert python_identity == identity
        assert getattr(python_identity, "_IdentityStorage__rust_identity", None) is None
        assert pickle.dumps(python_identity) == payload

    restored = pickle.loads(pickle.dumps(python_identity))
    assert restored == identity
    backing = restored.native_handle()
    assert type(backing) is native.ObjectKeyIdentity


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_native_identity_pickle_round_trip(protocol: int) -> None:
    native = pytest.importorskip("lmcache.v1.common._rust_core")
    identity = native.ObjectKeyIdentity(
        b"chunk", 2**80, "model\ud800", 3, "salt", {"tenant": "a\udfff"}
    )

    restored = pickle.loads(pickle.dumps(identity, protocol=protocol))

    assert type(restored) is native.ObjectKeyIdentity
    assert restored == identity
    assert hash(restored) == hash(identity)
    assert restored.chunk_hash == b"chunk"
    assert restored.kv_rank == 2**80
    assert restored.model_name == "model\ud800"
    assert restored.object_group_id == 3
    assert restored.cache_salt == "salt"
    assert restored.tags == {"tenant": "a\udfff"}


@pytest.mark.parametrize("tags", [{1: "tenant"}, {"tenant": 1}, {"": "tenant"}])
def test_native_and_python_identity_reject_invalid_tags(
    tags: dict[object, object],
) -> None:
    native = pytest.importorskip("lmcache.v1.common._rust_core")
    message = "tags require non-empty string names and string values"

    with pytest.raises(ValueError, match=message):
        ObjectKeyIdentity(b"chunk", 7, "model", tags=tags)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=message):
        native.ObjectKeyIdentity(b"chunk", 7, "model", tags=tags)
