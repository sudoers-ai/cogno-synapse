"""The cheap cloud link in front of a floor: on the platform's key, bounded, counted, never in the way."""

from __future__ import annotations

import logging

import pytest

from cogno_synapse import ModelLadder
from cogno_synapse.selection import (
    PLATFORM, UniformLadder, cloud_first, floor_spec, leaf_origins, platform_cloud_rung, stamp_origin,
)

from ._selection import environment  # noqa: F401 - a fixture

LADDER = ModelLadder({"providers": {
    "gemini": {"routing": {"LOW": "g-small"}}, "groq": {"routing": {"LOW": "q-small", "HIGH": "q-large"}}}})


class Link:
    def __init__(self, model, *, failure=None, native=False):
        self.model, self.failure, self.native, self.calls = model, failure, native, 0

    def supports_native_tools(self):
        return self.native

    async def generate(self, system, prompt):
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        return self.model, 1, 1


# ── which model ───────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("configured,providers,band,spec", [
    (" groq:named ", ("gemini",), "LOW", "groq:named"),          # the operator's word, as it is
    (None, ("openai", "gemini", "groq"), "LOW", "gemini:g-small"),   # the first one that has the band
    ("  ", ("gemini", "groq"), "HIGH", "groq:q-large"),
    ("", ("gemini",), "HIGH", ""), (None, (), "LOW", ""),
])
def test_the_operators_model_or_the_first_of_the_catalog(configured, providers, band, spec):
    assert floor_spec(configured, ladder=LADDER, providers=providers, band=band) == spec


# ── the link ──────────────────────────────────────────────────────────────────────────────────
def test_the_link_is_on_the_platforms_key_and_has_a_clock(environment):  # noqa: F811
    environment("openai")
    told = []
    link = platform_cloud_rung("openai:thinker", allowed=("openai",), timeout_s=7.5,
                               efforts={"thinker": "low"}, unavailable=lambda: told.append(1))
    assert (link.api_key, link.key_origin) == ("platform-key", PLATFORM)
    assert (link.timeout, link.temperature, link.reasoning_effort) == (7.5, 0.0, "low")
    assert told == []


@pytest.mark.parametrize("spec,reason", [
    ("openai:small", "no_key"),
    ("groq:small", "not_allowed"),                 # it has a key, and nobody said it may be spent
    ("OpenAI:small", "not_allowed"),
    ("ollama:small", "not_allowed"), ("small:8b", "not_allowed"), ("", "not_allowed"), (None, "not_allowed"),
])
def test_no_link_is_an_answer_and_it_is_counted(environment, caplog, spec, reason):  # noqa: F811
    environment("groq")
    told = []
    with caplog.at_level(logging.WARNING, logger="cogno_synapse"):
        link = platform_cloud_rung(spec, allowed=("openai", "ollama", "small", ""), timeout_s=5,
                                   unavailable=lambda: told.append(1))
    assert link is None and told == [1]
    assert [r.getMessage() for r in caplog.records] == [
        f"event=cloud_rung_unavailable reason={reason} spec={spec!r}"]


def test_a_counter_is_not_needed(environment, caplog):  # noqa: F811
    with caplog.at_level(logging.WARNING, logger="cogno_synapse"):
        assert platform_cloud_rung("openai:small", allowed=("openai",), timeout_s=5) is None
    assert caplog.messages == ["event=cloud_rung_unavailable reason=no_key spec='openai:small'"]
    environment("openai")
    assert platform_cloud_rung("openai:small", allowed=("openai",), timeout_s=5).key_origin == PLATFORM


@pytest.mark.parametrize("timeout_s", [0, -1, float("nan"), float("inf"), 3601, 10 ** 400, True, None, "5"],
                         ids=lambda v: str(v)[:6])
def test_a_link_without_a_clock_is_refused(environment, timeout_s):  # noqa: F811
    environment("openai")
    with pytest.raises(ValueError, match="timeout_s"):
        platform_cloud_rung("openai:small", allowed=("openai",), timeout_s=timeout_s)


def test_a_clock_may_be_short_or_an_hour_and_allowed_is_a_collection(environment):  # noqa: F811
    environment("openai")
    for seconds in (0.5, 3600):
        link = platform_cloud_rung("openai:small", allowed=("openai",), timeout_s=seconds)
        assert link.timeout == seconds
    with pytest.raises(TypeError, match="allowed"):
        platform_cloud_rung("openai:small", allowed="openai", timeout_s=5)


# ── in front of the floor ─────────────────────────────────────────────────────────────────────
def test_with_no_link_the_floor_is_the_same_object():
    floor = Link("local")
    assert cloud_first(floor, None) is floor


async def test_the_cloud_answers_and_the_floor_is_not_called():
    floor, cloud, told = Link("local"), Link("cheap"), []
    chain = cloud_first(floor, cloud, unavailable=lambda: told.append(1))
    assert (await chain.generate("", ""))[0] == chain.model == "cheap"
    assert (cloud.calls, floor.calls, told) == (1, 0, [])


async def test_the_floor_answers_when_the_cloud_fails_and_the_line_says_nothing_of_the_error(caplog):
    floor, told = Link("local"), []
    cloud = Link("cheap", failure=RuntimeError("key platform-key refused"))
    chain = cloud_first(floor, cloud, unavailable=lambda: told.append(1))
    with caplog.at_level(logging.WARNING, logger="cogno_synapse"):
        assert (await chain.generate("", ""))[0] == chain.model == "local"
    assert (cloud.calls, floor.calls, told) == (1, 1, [1]), "one try of each link"
    assert [r.getMessage() for r in caplog.records] == ["event=floor_rung_failed rung=cheap"]


async def test_a_counter_that_fails_does_not_cost_the_answer(caplog):
    def broken():
        raise OSError("quoting platform-key")

    chain = cloud_first(Link("local"), Link("cheap", failure=RuntimeError()), unavailable=broken)
    with caplog.at_level(logging.WARNING, logger="cogno_synapse"):
        assert (await chain.generate("", ""))[0] == "local"
        uncounted = cloud_first(Link("local"), Link("cheap", failure=OSError()))
        assert (await uncounted.generate("", ""))[0] == "local"
    failed, hook = "event=floor_rung_failed rung=cheap", "event=selection_hook_failed error=OSError"
    assert caplog.messages == [failed, hook, failed], "no text of the error, and no counter is no failure"


@pytest.mark.parametrize("cloud,floor,native", [
    (True, True, True), (True, False, False), (False, True, False), (False, False, False)])
def test_the_chain_offers_native_tools_only_when_every_link_has_them(cloud, floor, native):
    chain = cloud_first(Link("local", native=floor), Link("cheap", native=cloud))
    assert isinstance(chain, UniformLadder) and chain.supports_native_tools() is native


def test_a_link_that_says_nothing_of_tools_has_none():
    assert UniformLadder([Link("cheap", native=True), object()]).supports_native_tools() is False


def test_the_record_says_who_pays_for_each_link():
    chain = cloud_first(Link("local"), stamp_origin(Link("cheap"), PLATFORM))
    assert leaf_origins(chain) == [("cheap", PLATFORM), ("local", None)]
