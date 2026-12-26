"""The embedder of a deployment is the one its operator configured, at the width of its store."""

from __future__ import annotations

import logging
import traceback

import pytest

from cogno_synapse import (
    CachingEmbedder, GeminiEmbedder, MissingAPIKeyError, OllamaEmbedder, OpenAIEmbedder,
)
from cogno_synapse.selection import (
    EmbedderUnverifiedError, EmbeddingWidthError, build_embedder, embed_dimensions, embed_spec,
    verify_dimension,
)

from ._selection import environment  # noqa: F401 - a fixture


# ── what was configured ───────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("configured,spec", [
    ("openai:vectors", "openai:vectors"), ("  openai:vectors\n", "openai:vectors"),
    ("", "ollama:words"), ("  ", "ollama:words"), (None, "ollama:words")])
def test_the_configured_model_or_the_default(configured, spec):
    assert embed_spec(configured, default="ollama:words") == spec


@pytest.mark.parametrize("configured,width", [
    ("1024", 1024), ("1", 1), (" 384 ", 384), ("999999", 999999), ("", 512), (" ", 512), (None, 512)])
def test_the_configured_width_or_the_default(configured, width):
    assert embed_dimensions(configured, default=512) == embed_dimensions(
        configured, default=512, unchecked=True) == width


@pytest.mark.parametrize("configured,unchecked", [
    ("wide", 512), ("7.5", 512), ("9" * 5000, 512), ("0", 0), ("-4", -4), ("+3", 3), ("1_0", 10), ("٣", 3),
    ("1000000", 1000000)], ids=lambda v: str(v)[:7])
def test_a_width_that_is_none_is_refused_unless_asked_by_name(caplog, configured, unchecked):
    for asked in ({}, {"unchecked": None}, {"unchecked": 1}, {"unchecked": "true"}):
        with pytest.raises(ValueError, match="not a whole number above zero"):
            embed_dimensions(configured, default=512, **asked)
    with caplog.at_level(logging.WARNING, logger="cogno_synapse"):
        assert embed_dimensions(configured, default=512, unchecked=True) == unchecked
    assert caplog.messages == (["event=embed_width_unreadable using=512"] if unchecked == 512 else [])


# ── the embedder ──────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("spec,kind", [
    ("ollama:words", OllamaEmbedder), ("words:latest", OllamaEmbedder),
    ("openai:vectors", OpenAIEmbedder), ("gemini:vectors", GeminiEmbedder)])
def test_the_spec_chooses_the_embedder_and_nothing_else_does(environment, spec, kind):  # noqa: F811
    environment("openai", "gemini")
    bare = build_embedder(spec, dimensions=384, cache=False)
    kept = build_embedder(spec, dimensions=384)
    assert type(bare) is kind and bare.model == spec.removeprefix("ollama:").removeprefix(
        "openai:").removeprefix("gemini:")
    assert type(kept) is CachingEmbedder and type(kept._inner) is kind
    if kind is not OllamaEmbedder:
        assert (bare.dimensions, bare.api_key) == (384, "platform-key")


def test_the_address_is_the_local_models(caplog):
    with caplog.at_level(logging.INFO, logger="cogno_synapse"):
        there = build_embedder("words:latest", dimensions=384, base_url="http://box.example:1", cache=False)
    assert there.base_url == "http://box.example:1"
    assert build_embedder("words:latest", dimensions=384, cache=False).base_url == "http://localhost:11434"
    assert caplog.messages == ["event=embedder_selected spec=words:latest dimensions=384 cache=False"]


def test_no_key_and_no_such_embedder_are_refusals_and_not_another_embedder(environment):  # noqa: F811
    with pytest.raises(MissingAPIKeyError):
        build_embedder("openai:vectors", dimensions=384)
    environment("groq")
    with pytest.raises(NotImplementedError):
        build_embedder("groq:vectors", dimensions=384)


# ── the width it answers with ─────────────────────────────────────────────────────────────────
class Fixed:
    def __init__(self, answer):
        self.answer = answer

    async def embed(self, text):
        assert text
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize("allow", [False, True])
async def test_the_width_of_the_store_is_returned(caplog, allow):
    with caplog.at_level(logging.INFO, logger="cogno_synapse"):
        assert await verify_dimension(Fixed([0.1] * 6), expected=6, allow_unverified=allow) == 6
    assert caplog.messages == ["event=embed_dimension_ok dimensions=6"]


@pytest.mark.parametrize("allow", [False, True])
async def test_another_width_is_an_error_that_says_what_to_do(allow):
    with pytest.raises(EmbeddingWidthError) as caught:
        await verify_dimension(Fixed([0.1] * 9), expected=6, spec="openai:vectors", allow_unverified=allow)
    assert (caught.value.got, caught.value.expected) == (9, 6)
    assert str(caught.value) == (
        "The embedder 'openai:vectors' answers with 9 dimensions and the store expects 6. Point it at a "
        "model of 6 dimensions, or rebuild the store for 9 and embed every stored vector again: two "
        "embedding spaces in one column spoil the recall without an error.")


@pytest.mark.parametrize("answer,label", [
    (ConnectionError("quoting platform-key"), "ConnectionError"), ([], "empty_vector"),
    (None, "empty_vector"), (7, "TypeError")], ids=["down", "empty", "nothing", "no vector"])
async def test_no_vector_is_a_refusal_unless_asked_by_name(caplog, answer, label):
    for asked in ({}, {"allow_unverified": None}, {"allow_unverified": 1}):
        with pytest.raises(EmbedderUnverifiedError) as caught:
            await verify_dimension(Fixed(answer), expected=6, spec="openai:vectors", **asked)
        assert str(caught.value) == f"The embedder 'openai:vectors' gave no vector to measure ({label})."
        assert "platform-key" not in "".join(traceback.format_exception(None, caught.value, caught.tb))
    with caplog.at_level(logging.WARNING, logger="cogno_synapse"):
        assert await verify_dimension(Fixed(answer), expected=6, allow_unverified=True) == 0
    assert caplog.messages == [f"event=embed_dimension_unverified error={label}"]
