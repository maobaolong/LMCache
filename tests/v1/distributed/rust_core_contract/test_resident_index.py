# SPDX-License-Identifier: Apache-2.0
"""Ownership and identity checks for the native resident table."""

# Standard
import gc
import weakref

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey


class CollidingKey(ObjectKey):
    """Valid but deliberately colliding object keys."""

    def __hash__(self) -> int:
        return 1


def test_batch_resolves_collisions_without_changing_key_order() -> None:
    native = pytest.importorskip("lmcache.v1.distributed._rust_core").ResidentIndex()
    first = CollidingKey(b"same", "model", 0, tags={"tenant": "first"})
    second = CollidingKey(b"same", "model", 0, tags={"tenant": "second"})
    equal_first = CollidingKey(
        identity=first.identity, extra_attributes={"local": True}
    )
    missing = CollidingKey(b"same", "model", 0, tags={"tenant": "other"})
    native.put(first, "old")
    native.put(second, "two")
    native.put(equal_first, "one")

    assert native.get_many([second, missing, equal_first, first]) == [
        "two",
        None,
        "one",
        "one",
    ]
    assert native.items()[0][0] is first
    assert native.pop(equal_first) == "one"
    assert native.get(first) is None
    with pytest.raises(KeyError):
        native.pop(missing)
    assert native.items() == [(second, "two")]


def test_native_index_does_not_keep_reference_cycles_alive() -> None:
    native = pytest.importorskip("lmcache.v1.distributed._rust_core").ResidentIndex

    class State:
        def __init__(self) -> None:
            self.index = native()

    state = State()
    state.index.put(ObjectKey(b"hash", "model", 0), state)
    ref = weakref.ref(state)
    del state
    gc.collect()
    assert ref() is None
