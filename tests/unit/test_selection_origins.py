"""Whose key a backend spends is written once, and every doubt reads as "not measured"."""

from __future__ import annotations

from types import SimpleNamespace as Backend

import pytest

from cogno_synapse import FallbackBackend
from cogno_synapse.selection import PLATFORM, TENANT, leaf_origins, origin_for, origins_of, stamp_origin


def made(model, origin="absent"):
    backend = Backend(model=model)
    return backend if origin == "absent" else stamp_origin(backend, origin)


def test_the_words_a_ledger_keeps():
    assert (TENANT, PLATFORM) == ("tenant", "platform")


def test_the_stamp_is_written_over_and_the_object_is_the_same():
    backend = made("small", TENANT)
    assert backend.key_origin == TENANT
    assert stamp_origin(backend, None) is backend and backend.key_origin is None


def test_a_backend_that_takes_no_attribute_is_not_measured():
    class Closed:
        __slots__ = ("model",)

    backend = Closed()
    backend.model = "small"
    assert stamp_origin(backend, TENANT) is backend
    assert leaf_origins(backend) == [("small", None)]


def test_a_chain_is_opened_to_its_ends():
    inner = FallbackBackend([made("middle", TENANT), made("large")])
    chain = FallbackBackend([made("small", PLATFORM), inner, made(None, TENANT), made("", TENANT), object()])
    assert leaf_origins(chain) == [("small", PLATFORM), ("middle", TENANT), ("large", None)]


def test_a_link_that_is_twice_in_a_chain_is_read_twice_and_a_chain_in_itself_once():
    link = made("small", TENANT)
    chain = Backend(backends=[link, link])
    assert leaf_origins(chain) == [("small", TENANT)] * 2
    chain.backends.append(chain)
    assert leaf_origins(chain) == [("small", TENANT)] * 2


def test_the_origins_of_one_attempt():
    found = origins_of([made("small", TENANT), None, made("small", TENANT), made("large", PLATFORM),
                        made("small", PLATFORM), made("local")])
    assert found == {"small": [TENANT, PLATFORM], "large": [PLATFORM], "local": [None]}


@pytest.mark.parametrize("model,origin", [
    ("large", PLATFORM), ("small", None), ("local", None), ("elsewhere", None), ("none", None), (None, None)])
def test_one_origin_is_an_answer_and_two_are_a_doubt(model, origin):
    found = {"small": [TENANT, PLATFORM], "large": [PLATFORM], "local": [None], "none": []}
    assert origin_for(model, found) == origin
