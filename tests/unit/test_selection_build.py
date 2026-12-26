"""A backend leaves the builder with the key that was chosen for it, and says whose it is."""

from __future__ import annotations

from dataclasses import replace

import pytest

from cogno_synapse import FallbackBackend, MissingAPIKeyError, OllamaBackend, OpenAIBackend, create_backend
from cogno_synapse.selection import (
    PLATFORM, TENANT, KeyChoice, KeyStoreUnavailableError, ModelRouter, StageKnobs, build_backend,
    build_chosen, leaf_origins, with_effort,
)

from ._selection import KEY_ENVS, RULES, Store, environment  # noqa: F401 - a fixture


@pytest.fixture(autouse=True)
def platform(environment):  # noqa: F811
    environment("openai", "xai", "bedrock")


async def build(*specs, secrets=None, tenant_id="north", rules=RULES, **more):
    return await build_backend(list(specs), secrets=secrets, tenant_id=tenant_id, rules=rules, **more)


async def test_the_tenants_key_goes_with_the_call_and_the_platforms_stays():
    backend = await build("openai:small", secrets=Store(openai="tenant-key"))
    assert isinstance(backend, OpenAIBackend) and backend.model == "small"
    assert (backend.api_key, backend.key_origin) == ("tenant-key", TENANT)


async def test_an_alias_goes_to_its_own_address_with_the_key_of_the_other_name():
    backend = await build("grok:small", secrets=Store(xai="tenant-key"))
    assert (backend.api_key, backend.base_url) == ("tenant-key", "https://api.x.ai/v1")


async def test_the_platforms_key_goes_only_when_the_rule_says_so():
    with pytest.raises(MissingAPIKeyError):
        await build("openai:small", secrets=Store())
    paid = await build("openai:small", secrets=Store(), rules=replace(RULES, platform_pays_without_key=True))
    assert (paid.api_key, paid.key_origin) == ("platform-key", PLATFORM)


async def test_nobody_pays_when_the_platform_may_and_has_no_key(environment, monkeypatch):  # noqa: F811
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        await build("openai:small", secrets=Store(), rules=replace(RULES, platform_pays_without_key=True))


async def test_a_chain_keeps_the_order_and_each_link_its_own_payer():
    breaker, retry, metrics = object(), object(), object()
    chain = await build("grok:one", "openai:two", "ollama:three", secrets=Store(xai="tenant-key"),
                        rules=replace(RULES, platform_pays_without_key=True), temperature=0.3,
                        breaker=breaker, retry=retry, metrics=metrics)
    assert isinstance(chain, FallbackBackend)
    assert [(b.model, b.key_origin, b.temperature) for b in chain.backends] == [
        ("one", TENANT, 0.3), ("two", PLATFORM, 0.3), ("three", None, 0.3)]
    assert (chain._breaker, chain._policy, chain._metrics) == (breaker, retry, metrics)
    plain = await build("ollama:one", "ollama:two")
    assert (plain._breaker, plain._policy, plain._metrics) == (None, None, None)


@pytest.mark.parametrize("secrets,error", [
    (Store(openai="tenant-key"), MissingAPIKeyError), (Store(OSError()), KeyStoreUnavailableError)],
    ids=["one link has no key", "the store is down"])
async def test_a_link_nobody_can_pay_for_refuses_the_chain(secrets, error):
    with pytest.raises(error):
        await build("ollama:local", "openai:one", "anthropic:two", secrets=secrets)


async def test_a_local_model_is_built_with_no_store_at_the_address_given():
    backend = await build("some-model:8b", tenant_id="", base_url="http://box.example:11434")
    assert isinstance(backend, OllamaBackend)
    assert (backend.base_url, backend.key_origin) == ("http://box.example:11434", None)
    assert (await build("some-model:8b")).base_url == create_backend("some-model:8b").base_url


@pytest.mark.parametrize("specs,error", [
    ([], ValueError), ((), ValueError), ("openai:small", TypeError), ([None], TypeError)], ids=repr)
async def test_the_specs_are_a_list_with_something_in_it(specs, error):
    with pytest.raises(error, match="build_backend (needs at least one|takes a list of) model spec"):
        await build_backend(specs, secrets=Store(openai="tenant-key"), tenant_id="north", rules=RULES)


@pytest.mark.parametrize("missing", ["secrets", "tenant_id", "rules"])
async def test_who_pays_has_no_default(missing):
    said = {"secrets": Store(), "tenant_id": "north", "rules": RULES}
    del said[missing]
    with pytest.raises(TypeError, match=missing):
        await build_backend(["ollama:local"], **said)


# ── the reasoning effort of a model ───────────────────────────────────────────────────────────
EFFORTS = {"thinker": "low", "thinker:long": "high"}


async def test_the_effort_belongs_to_the_model():
    chain = await build("openai:thinker", "openai:small", secrets=Store(openai="tenant-key"), efforts=EFFORTS)
    assert [b.reasoning_effort for b in chain.backends] == ["low", None]
    assert build_chosen("openai:thinker", KeyChoice()).reasoning_effort is None
    assert build_chosen("openai:thinker:long", KeyChoice(), efforts=EFFORTS).reasoning_effort == "high"


def test_the_operators_effort_wins(monkeypatch):
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "high")
    assert build_chosen("openai:thinker", KeyChoice(), efforts=EFFORTS).reasoning_effort == "high"


def test_a_backend_that_has_no_effort_gets_none():
    backend = create_backend("ollama:thinker")
    assert with_effort(backend, "ollama:thinker", EFFORTS) is backend
    assert not hasattr(backend, "reasoning_effort")
    assert with_effort(backend, "", None) is backend


def test_the_choice_is_what_the_backend_is_built_with():
    backend = build_chosen("openai:small", KeyChoice("tenant-key", TENANT), timeout=7)
    assert (backend.api_key, backend.key_origin, backend.timeout) == ("tenant-key", TENANT, 7)
    backend = build_chosen("openai:small", KeyChoice(None, PLATFORM))
    assert (backend.api_key, backend.key_origin) == ("platform-key", PLATFORM)
    assert build_chosen("ollama:local", KeyChoice()).base_url == create_backend("ollama:local").base_url
    assert build_chosen("openai:small", KeyChoice()).key_origin is None, "not measured stays not measured"


@pytest.mark.parametrize("spec", [
    "openai:m", "xai:m", "groq:m", "anthropic:m", "gemini:m", "bedrock:m", "ollama:m"])
def test_the_tenant_is_not_recorded_as_the_payer_of_a_call_without_its_key(spec, environment):  # noqa: F811
    """With no key the factory reads the platform's: the platform pays, and the record says the tenant."""
    environment(*KEY_ENVS)
    for armed in (False, True):
        with pytest.raises(MissingAPIKeyError, match="is not the tenant's to pay"):
            build_chosen(spec, KeyChoice(None, TENANT), any_answer_is_a_key=armed)


@pytest.mark.parametrize("spec,key", [
    ("openai:m", ""), ("openai:m", "  "), ("openai:m", 0), ("bedrock:m", "tenant-key")], ids=repr)
def test_nor_with_one_that_never_reaches_the_call(spec, key):
    for armed in ({}, {"any_answer_is_a_key": 1}):
        with pytest.raises(MissingAPIKeyError, match="is not the tenant's to pay"):
            build_chosen(spec, KeyChoice(key, TENANT), **armed)
    assert build_chosen(spec, KeyChoice(key, TENANT), any_answer_is_a_key=True).key_origin == TENANT


async def test_the_unsafe_rule_reaches_the_builder():
    rules = replace(RULES, any_answer_is_a_key=True)
    store = Store(openai="")
    paid = await build("openai:small", secrets=store, rules=rules)
    assert (paid.api_key, paid.key_origin) == ("platform-key", TENANT)
    routed = ModelRouter(store, stages={"act": StageKnobs(("act_model",))}, rules=rules)
    found = await routed.backends_for("north", {"act_model": "openai:small"})
    assert leaf_origins(found["act_backend"]) == [("small", TENANT)]


@pytest.mark.parametrize("spec,address", [
    ("openai:m", "https://gateway.example/v1/"), ("xai:m", "https://api.x.ai/v1/")])
async def test_what_the_environment_adds_to_a_tenants_key(spec, address, monkeypatch):
    """Not a promise of this package: the note in ``keys`` says it, and this is where it was read."""
    monkeypatch.setenv("OPENAI_ORG_ID", "platform-organisation")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "platform-project")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    backend = await build(spec, secrets=Store(openai="tenant-key", xai="tenant-key"))
    client = backend._client()
    assert (client.api_key, str(client.base_url)) == ("tenant-key", address)
    sent = {name.lower(): value for name, value in client.default_headers.items()}
    assert (sent["openai-organization"], sent["openai-project"]) == (
        "platform-organisation", "platform-project")
    await backend.aclose()
