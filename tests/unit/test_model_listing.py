"""The live model listing: only a live answer may refuse a model, and the key never leaves.

No network: ``fetch`` is a double, or ``httpx`` answers from a ``MockTransport``. No key is real.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from cogno_synapse import API_KEY_PROBES, Listing, LiveModels, fetch_models
from cogno_synapse.model_listing import (
    LISTING,
    LIVE,
    NO_KEY,
    NO_LISTING,
    STATUSES,
    TTL_S,
    UNAVAILABLE,
)

KEY = "sk-test-not-real"


class _Fetch:
    """``{url: (status, [ids])}``, or an exception to raise; records what it was asked."""

    def __init__(self, answers) -> None:
        self.answers = answers
        self.calls: "list[tuple[str, str]]" = []

    async def __call__(self, url, key):
        self.calls.append((url, key))
        if isinstance(self.answers, Exception):
            raise self.answers
        return self.answers[url]


def _openai(status=200, ids=("model-a", "model-b", "")):
    return _Fetch({LISTING["openai"]: (status, list(ids))})


# ── the table ────────────────────────────────────────────────────────────────────────
def test_the_table_is_the_key_probes_and_only_ever_lists():
    """Mutation: a hand-copied URL here drifts from the probe's without a word."""
    assert dict(LISTING) == {"openai": "https://api.openai.com/v1/models",
                             "groq": "https://api.groq.com/openai/v1/models"}
    assert all(url == API_KEY_PROBES[p][0] and API_KEY_PROBES[p][1] == "bearer"
               for p, url in LISTING.items())


# ── the answer ───────────────────────────────────────────────────────────────────────
async def test_a_live_listing_refuses_what_it_does_not_carry():
    got = await LiveModels(fetch=_openai(), now=lambda: 7.0).listing(" OpenAI ", KEY)
    assert got == Listing("openai", LIVE, frozenset({"model-a", "model-b"}), 7.0)
    assert got.live and got.refuses("model-gone") and not got.refuses("model-a")
    assert not got.refuses(""), "no model named is nothing to refuse"


@pytest.mark.parametrize("fetch,provider,key,status", [
    (_openai(500, []), "openai", KEY, UNAVAILABLE),
    (_openai(401, []), "openai", KEY, UNAVAILABLE),
    (_openai(200, []), "openai", KEY, UNAVAILABLE),
    (_openai(200, ["", " "]), "openai", KEY, UNAVAILABLE),
    (_Fetch(ConnectionError("no route")), "openai", KEY, UNAVAILABLE),
    (_openai(), "openai", "", NO_KEY),
    (_openai(), "anthropic", KEY, NO_LISTING),
    (_openai(), None, KEY, NO_LISTING),
], ids=["500", "401", "200-empty", "200-no-id", "transport", "no-key", "no-listing",
        "no-provider"])
async def test_every_other_status_is_fail_open(fetch, provider, key, status):
    got = await LiveModels(fetch=fetch).listing(provider, key)
    assert got.status == status in STATUSES
    assert not got.live and not got.refuses("model-gone") and got.models == frozenset()


async def test_nobody_is_asked_without_a_key_or_a_listing():
    fetch = _openai()
    live = LiveModels(fetch=fetch)
    await live.listing("openai", "")
    await live.listing("anthropic", KEY)
    assert fetch.calls == []


# ── the cache ────────────────────────────────────────────────────────────────────────
async def test_one_request_per_provider_and_key_per_day():
    clock, fetch = [0.0], _openai()
    live = LiveModels(fetch=fetch, now=lambda: clock[0])
    first = await live.listing("openai", KEY)
    clock[0] = TTL_S - 1
    assert await live.listing("openai", KEY) is first and len(fetch.calls) == 1
    await live.listing("openai", "sk-another-account")          # another key sees another list
    assert len(fetch.calls) == 2
    clock[0] = TTL_S
    assert (await live.listing("openai", KEY)).fetched_at == TTL_S and len(fetch.calls) == 3
    await live.listing("openai", KEY, refresh=True)
    assert len(fetch.calls) == 4


@pytest.mark.parametrize("status", [503, 200])
async def test_a_failure_is_not_remembered(status):
    """A 200 with nothing in it is one of them: kept for a day, it would refuse every model."""
    fetch = _openai(status, [])
    live = LiveModels(fetch=fetch)
    assert (await live.listing("openai", KEY)).status == UNAVAILABLE
    fetch.answers = {LISTING["openai"]: (200, ["model-a"])}
    assert (await live.listing("openai", KEY)).live


async def test_a_caller_with_another_provider_brings_its_own_table():
    fetch = _Fetch({"https://models.test/v1/models": (200, ["m"])})
    live = LiveModels(fetch=fetch, listings={"mine": "https://models.test/v1/models"})
    assert (await live.listing("mine", KEY)).models == {"m"}
    assert (await live.listing("openai", KEY)).status == NO_LISTING


# ── what is logged ───────────────────────────────────────────────────────────────────
async def test_a_listing_that_does_not_answer_is_logged_without_the_key(caplog):
    with caplog.at_level(logging.DEBUG, logger="cogno_synapse"):
        await LiveModels(fetch=_openai(503, [])).listing("openai", KEY)
        await LiveModels(fetch=_Fetch(ConnectionError(f"Bearer {KEY}"))).listing("openai", KEY)
        await LiveModels(fetch=_openai(200, [""])).listing("openai", KEY)
    assert [(r.name, r.levelname, r.getMessage()) for r in caplog.records] == [
        ("cogno_synapse.model_listing", "WARNING",
         "event=model_listing_unavailable provider=openai status=503"),
        ("cogno_synapse.model_listing", "WARNING",
         "event=model_listing_unavailable provider=openai error=ConnectionError"),
        ("cogno_synapse.model_listing", "WARNING",
         "event=model_listing_unavailable provider=openai status=empty")]


# ── the request ──────────────────────────────────────────────────────────────────────
def _answer(monkeypatch, response: httpx.Response) -> "list[httpx.Request]":
    seen: "list[httpx.Request]" = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    return seen


async def test_fetch_sends_a_bearer_GET_and_reads_the_ids(monkeypatch):
    seen = _answer(monkeypatch, httpx.Response(200, json={
        "object": "list", "data": [{"id": "model-a"}, {"object": "model"}, "junk", {"id": "b"}]}))
    assert await fetch_models(LISTING["openai"], KEY) == (200, ["model-a", "", "b"])
    assert [(r.method, str(r.url), r.headers["authorization"]) for r in seen] == [
        ("GET", LISTING["openai"], f"Bearer {KEY}")]


async def test_fetch_gives_the_status_of_a_refusal_and_no_ids(monkeypatch):
    _answer(monkeypatch, httpx.Response(401, json={"data": [{"id": "model-a"}]}))
    assert await fetch_models(LISTING["openai"], KEY) == (401, [])


@pytest.mark.parametrize("body", [
    {}, {"data": None}, {"data": []}, {"data": {"id": "model-a"}}, {"data": "model-a"},
    {"data": ["model-a"]}, {"data": [{"name": "model-a"}]}, {"data": [{"id": {"of": "model-a"}}]},
    ["model-a"], 3,
], ids=repr)
async def test_a_200_in_another_shape_is_an_unavailable_listing(body, monkeypatch):
    """Every shape that names no model, from a proxy's empty object to a changed payload."""
    _answer(monkeypatch, httpx.Response(200, json=body))
    got = await LiveModels().listing("openai", KEY)
    assert got.status == UNAVAILABLE and not got.refuses("model-a")


async def test_a_200_that_is_not_json_is_an_unavailable_listing(monkeypatch):
    _answer(monkeypatch, httpx.Response(200, text="<html>maintenance</html>"))
    assert (await LiveModels().listing("openai", KEY)).status == UNAVAILABLE
