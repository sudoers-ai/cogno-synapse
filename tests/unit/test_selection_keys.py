"""Who pays for a call: the tenant's key, the platform's by a named rule, or nobody (a refusal).

The platform's key is in the environment in every test here, for every provider. So a rule that lets go
does not fail to build: it charges the platform, and the test sees it."""

from __future__ import annotations

import traceback
from dataclasses import FrozenInstanceError, replace

import pytest

from cogno_synapse import InMemoryApiKeyStore, MissingAPIKeyError
from cogno_synapse.selection import (
    PLATFORM, TENANT, ApiKeySecrets, KeyChoice, KeyRules, KeyStoreUnavailableError, choose_key,
    cloud_providers, key_slot, platform_origin,
)

from ._selection import KEY_ENVS, RULES, Store, environment  # noqa: F401 - a fixture

ANY = "openai:some-model"
PLATFORM_MAY = replace(RULES, platform_pays_without_key=True)
GENEROUS = replace(PLATFORM_MAY, platform_pays_without_tenant=True)


@pytest.fixture(autouse=True)
def _platform_has_every_key(environment):  # noqa: F811
    environment(*KEY_ENVS)


async def choose(spec=ANY, *, secrets=None, tenant_id="north", rules=RULES):
    return await choose_key(spec, secrets=secrets, tenant_id=tenant_id, rules=rules)


# ── the tenant pays ───────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("rules", [RULES, GENEROUS], ids=["strict", "generous"])
async def test_a_stored_key_is_the_one_that_is_spent(rules):
    store = Store(openai="tenant-key")
    assert await choose(secrets=store, rules=rules) == KeyChoice("tenant-key", TENANT)
    assert store.asked == [("north", "openai_key")]


async def test_the_prefix_is_read_as_the_factory_reads_it():
    choice = await choose("OpenAI:some-model", secrets=Store(openai="tenant-key"), rules=GENEROUS)
    assert choice == KeyChoice("tenant-key", TENANT)


@pytest.mark.parametrize("spec", ["grok:some-model", "xai:some-model"])
async def test_two_names_of_one_provider_spend_the_same_key(spec):
    assert await choose(spec, secrets=Store(xai="tenant-key")) == KeyChoice("tenant-key", TENANT)


@pytest.mark.parametrize("offered,by_own_name", [
    (("grok", "xai"), ()), (("xai", "grok"), ()), (("openai", "xai"), ("grok",))],
    ids=["both offered", "in the other order", "one by its own name"])
@pytest.mark.parametrize("extra", [{}, {"platform_pays_without_key": True}], ids=["strict", "generous"])
async def test_a_key_stored_under_the_other_offered_name_is_found(offered, by_own_name, extra):
    rules = KeyRules(offered=offered, by_own_name=by_own_name, **extra)
    store = Store(xai="tenant-key")
    assert await choose("grok:some-model", secrets=store, rules=rules) == KeyChoice("tenant-key", TENANT)
    assert store.asked == [("north", "grok_key"), ("north", "xai_key")], "its own name comes first"


async def test_the_keys_own_name_wins_and_the_other_is_not_asked():
    store = Store(xai="tenant-key", grok="other-key")
    rules = KeyRules(offered=("grok", "xai"))
    assert await choose("xai:some-model", secrets=store, rules=rules) == KeyChoice("tenant-key", TENANT)
    assert store.asked == [("north", "xai_key")]


async def test_another_tenants_key_is_not_found():
    with pytest.raises(MissingAPIKeyError):
        await choose(secrets=Store(openai="tenant-key"), tenant_id="south")


# ── nobody pays ───────────────────────────────────────────────────────────────────────────────
async def test_no_key_is_a_refusal():
    with pytest.raises(MissingAPIKeyError, match="needs the tenant's own key, and there is none"):
        await choose(secrets=Store(xai="tenant-key"))


async def test_a_provider_with_no_place_for_a_key_is_a_refusal_and_the_store_is_not_asked():
    store = Store(moonshot="tenant-key", kimi="tenant-key")
    with pytest.raises(MissingAPIKeyError):
        await choose("kimi:some-model", secrets=store)
    assert store.asked == []


@pytest.mark.parametrize("secrets,tenant_id", [
    (None, "north"), (Store(openai="tenant-key"), ""), (Store(openai="tenant-key"), None), (None, "")],
    ids=["no store", "empty tenant", "no tenant", "neither"])
@pytest.mark.parametrize("rules", [RULES, replace(RULES, platform_pays_without_key=True)],
                         ids=["strict", "without a key"])
async def test_a_call_that_is_nobodys_is_a_refusal(secrets, tenant_id, rules):
    with pytest.raises(MissingAPIKeyError, match="no key store or no tenant_id"):
        await choose(secrets=secrets, tenant_id=tenant_id, rules=rules)


#: Everything the platform may be asked to pay for, and still not this.
EVERY_PERMISSION = replace(GENEROUS, prefix_as_written=True, unrecorded=("groq",),
                           platform_pays_unasked=True)


@pytest.mark.parametrize("rules", [RULES, GENEROUS, EVERY_PERMISSION],
                         ids=["strict", "generous", "every permission"])
@pytest.mark.parametrize("store", [
    Store(ConnectionError("no route")), Store(TimeoutError()), Store(openai=""), Store(openai="  \n"),
    Store(openai=b"tenant-key"), Store(openai=0), Store(openai=False)],
    ids=["down", "slow", "empty", "blank", "bytes", "zero", "false"])
async def test_a_store_that_cannot_be_read_never_makes_the_platform_pay(store, rules):
    with pytest.raises(KeyStoreUnavailableError):
        await choose(secrets=store, rules=rules)


async def test_a_store_that_is_no_store_is_a_refusal():
    with pytest.raises(KeyStoreUnavailableError):
        await choose(secrets=object(), rules=GENEROUS)


@pytest.mark.parametrize("rules", [RULES, GENEROUS], ids=["strict", "generous"])
async def test_a_key_that_cannot_reach_the_call_is_a_refusal(rules):
    """Bedrock reads the credentials of the process: the call would leave with the platform's."""
    rules = replace(rules, offered=("bedrock",))
    with pytest.raises(MissingAPIKeyError, match="would never reach the call"):
        await choose("bedrock:some-model", secrets=Store(bedrock="tenant-key"), rules=rules)


async def test_the_refusal_names_the_stores_error_by_its_class_only():
    store = Store(ConnectionError("postgres://user:hunter@db refused"))
    with pytest.raises(KeyStoreUnavailableError) as caught:
        await choose(secrets=store)
    assert str(caught.value) == "the key store did not answer for 'openai' (ConnectionError)"
    assert "hunter" not in "".join(traceback.format_exception(None, caught.value, caught.tb))
    assert caught.value.__context__ is store.failure, "code still finds it"


# ── the platform pays, by name ────────────────────────────────────────────────────────────────
async def test_the_platform_pays_for_a_tenant_without_a_key_when_the_rule_says_so():
    store = Store()
    rules = replace(RULES, platform_pays_without_key=True)
    assert await choose(secrets=store, rules=rules) == KeyChoice(None, PLATFORM)
    assert store.asked == [("north", "openai_key")], "it asked before it decided"
    assert await choose("kimi:some-model", secrets=store, rules=rules) == KeyChoice(None, PLATFORM)
    assert await choose("bedrock:some-model", secrets=store, rules=rules) == KeyChoice(None, PLATFORM)


@pytest.mark.parametrize("rules", [
    PLATFORM_MAY, GENEROUS, replace(PLATFORM_MAY, platform_pays_unasked=1),
    replace(PLATFORM_MAY, platform_pays_unasked="true")], ids=["one", "both", "1", "text"])
async def test_the_platform_pays_for_a_provider_nobody_offers_only_after_the_store_said_no(rules):
    down = Store(ConnectionError("no route"))
    with pytest.raises(KeyStoreUnavailableError):
        await choose("deepseek:some-model", secrets=down, rules=rules)
    assert down.asked == [("north", "deepseek_key")]
    empty = Store()
    assert await choose("kimi:some-model", secrets=empty, rules=rules) == KeyChoice(None, PLATFORM)
    assert empty.asked == [("north", "kimi_key"), ("north", "moonshot_key")], "under both its names"


@pytest.mark.parametrize("spec,stored", [
    ("deepseek:some-model", "deepseek"), ("kimi:some-model", "moonshot"), ("grok:some-model", "grok"),
    ("xai:some-model", "grok")])
async def test_a_key_found_under_a_name_nobody_offers_is_spent_before_the_platforms(spec, stored):
    store = Store(**{stored: "tenant-key"})
    assert await choose(spec, secrets=store, rules=PLATFORM_MAY) == KeyChoice("tenant-key", TENANT)


async def test_the_platform_pays_unasked_only_when_a_rule_says_so():
    rules = replace(PLATFORM_MAY, platform_pays_unasked=True)
    store = Store(ConnectionError("no route"), deepseek="tenant-key")
    assert await choose("deepseek:some-model", secrets=store, rules=rules) == KeyChoice(None, PLATFORM)
    assert store.asked == []
    with pytest.raises(KeyStoreUnavailableError):                # an offered one is still asked for
        await choose(secrets=store, rules=rules)
    with pytest.raises(MissingAPIKeyError):                      # it lets nobody pay by itself
        await choose("deepseek:some-model", secrets=store, rules=replace(RULES, platform_pays_unasked=True))


async def test_a_call_that_is_nobodys_is_recorded_as_not_measured():
    rules = replace(RULES, platform_pays_without_tenant=True)
    store = Store(openai="tenant-key")
    assert await choose(rules=rules) == KeyChoice(None, None)
    assert await choose(secrets=store, tenant_id="", rules=rules) == KeyChoice(None, None)
    assert store.asked == []
    with pytest.raises(MissingAPIKeyError):                      # it says nothing of a known tenant
        await choose(secrets=Store(), rules=rules)


@pytest.mark.parametrize("armed", [1, "true", "false", None, [True]], ids=repr)
async def test_only_a_literal_true_arms_a_switch(armed):
    rules = replace(RULES, platform_pays_without_key=armed, platform_pays_without_tenant=armed,
                    any_answer_is_a_key=armed, prefix_as_written=armed)
    with pytest.raises(MissingAPIKeyError):
        await choose(secrets=Store(), rules=rules)
    with pytest.raises(MissingAPIKeyError):
        await choose(rules=rules)
    with pytest.raises(KeyStoreUnavailableError):
        await choose(secrets=Store(openai=""), rules=rules)
    choice = await choose("OPENAI:some-model", secrets=Store(openai="tenant-key"), rules=rules)
    assert choice.origin == TENANT
    with pytest.raises(MissingAPIKeyError):
        await choose("bedrock:some-model", secrets=Store(bedrock="tenant-key"),
                     rules=replace(rules, offered=("bedrock",)))


def test_a_rule_and_a_choice_do_not_change_after_they_are_made():
    with pytest.raises(FrozenInstanceError):
        RULES.platform_pays_without_key = True
    with pytest.raises(FrozenInstanceError):
        KeyChoice("tenant-key", TENANT).origin = PLATFORM


# ── a local model ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("spec", ["some-model:8b", "ollama:some-model", "Ollama:some-model", "openai", ""])
async def test_a_local_model_needs_no_key_and_the_store_is_not_asked(spec):
    store = Store(ConnectionError(), openai="tenant-key")
    assert await choose(spec, secrets=store) == KeyChoice(None, None)
    assert await choose(spec) == KeyChoice(None, None)
    assert store.asked == []


# ── the options that make the answer less true ────────────────────────────────────────────────
@pytest.mark.parametrize("value", ["", " ", b"tenant-key", 0], ids=repr)
async def test_any_answer_counts_as_the_tenants_key_when_asked_for(value):
    rules = replace(RULES, any_answer_is_a_key=True)
    assert await choose(secrets=Store(openai=value), rules=rules) == KeyChoice(value, TENANT)
    with pytest.raises(MissingAPIKeyError):                      # None is still "no key"
        await choose(secrets=Store(), rules=rules)
    with pytest.raises(KeyStoreUnavailableError):                # and a store that is down is no answer
        await choose(secrets=Store(OSError()), rules=rules)


async def test_any_answer_counts_for_a_provider_that_takes_no_key_too():
    rules = KeyRules(offered=("bedrock",), any_answer_is_a_key=True)
    choice = await choose("bedrock:some-model", secrets=Store(bedrock="tenant-key"), rules=rules)
    assert choice == KeyChoice("tenant-key", TENANT)


async def test_the_prefix_as_written_hides_the_key_and_the_record():
    store = Store(openai="tenant-key")
    rules = replace(GENEROUS, prefix_as_written=True)
    assert await choose("OpenAI:some-model", secrets=store, rules=rules) == KeyChoice(None, None)
    assert store.asked == []
    assert await choose(secrets=store, rules=rules) == KeyChoice("tenant-key", TENANT)
    with pytest.raises(MissingAPIKeyError):                      # it does not make the platform pay
        await choose("OpenAI:some-model", secrets=store, rules=replace(RULES, prefix_as_written=True))
    assert await choose("openai", secrets=store, rules=rules) == KeyChoice("tenant-key", TENANT)


async def test_a_provider_can_be_left_out_of_the_record_and_not_out_of_the_rule():
    rules = replace(GENEROUS, unrecorded=("grok",))
    paid = await choose("grok:m", secrets=Store(xai="tenant-key"), rules=rules)
    assert paid == KeyChoice("tenant-key", None)
    assert await choose("grok:m", secrets=Store(), rules=rules) == KeyChoice(None, None)
    assert await choose("xai:m", secrets=Store(), rules=rules) == KeyChoice(None, PLATFORM)
    with pytest.raises(MissingAPIKeyError):
        await choose("grok:m", secrets=Store(), rules=replace(RULES, unrecorded=("grok",)))


# ── where a key is stored ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("provider,slot", [
    ("openai", "openai"), ("xai", "xai"), ("grok", "xai"),
    ("groq", None),                      # a provider of its own that the console does not offer
    ("kimi", None), ("moonshot", None),  # the same key as each other, and no offered one has it
    ("deepseek", None), ("ollama", None), ("some-model", None), ("", None), ("OpenAI", None),
])
def test_the_slot_of_a_provider(provider, slot):
    assert key_slot(provider, RULES) == slot


def test_an_alias_works_in_both_directions_and_an_offered_name_comes_first():
    assert key_slot("moonshot", KeyRules(offered=("kimi",))) == "kimi"
    assert key_slot("kimi", KeyRules(offered=("moonshot", "kimi"))) == "kimi"


def test_a_provider_looked_for_by_its_own_name_has_a_slot():
    rules = KeyRules(offered=("openai", "xai"), by_own_name=("groq",))
    assert [key_slot(p, rules) for p in ("groq", "grok", "gemini")] == ["groq", "xai", None]


@pytest.mark.parametrize("field", ["offered", "by_own_name", "unrecorded"])
@pytest.mark.parametrize("name", ["OpenAI", "openai ", "opnai", "ollama", "some-search", ""], ids=repr)
def test_a_name_that_is_no_providers_is_refused(field, name):
    """It would match no spec, so the key kept under it would never be found, and the platform pays."""
    with pytest.raises(ValueError, match=f"^{field} takes provider names as cloud_providers"):
        KeyRules(**{"offered": (), field: ("openai", name)})


def test_the_cloud_is_the_factorys_table():
    assert cloud_providers() == set(KEY_ENVS)


@pytest.mark.parametrize("field", ["offered", "by_own_name", "unrecorded"])
@pytest.mark.parametrize("value", ["openai", [1], [None]], ids=repr)
def test_a_list_of_names_is_a_list_of_names(field, value):
    with pytest.raises(TypeError, match=field):
        KeyRules(**{"offered": (), field: value})


def test_the_names_may_come_from_anything_that_is_read_once():
    assert KeyRules(offered=(name for name in ("openai", "xai"))).offered == {"openai", "xai"}


def test_offered_has_no_default():
    with pytest.raises(TypeError):
        KeyRules()


def test_the_record_of_a_backend_the_platform_builds_for_itself():
    assert platform_origin(ANY, RULES) == platform_origin("OpenAI:m", RULES) == PLATFORM
    assert platform_origin("ollama:some-model", RULES) is None
    assert platform_origin("grok:m", replace(RULES, unrecorded=("grok",))) is None
    assert platform_origin("OpenAI:m", replace(RULES, prefix_as_written=True)) is None


def test_the_key_is_not_in_the_repr():
    assert repr(KeyChoice("tenant-key", TENANT)) == "KeyChoice(origin='tenant')"


# ── the view over the keys of a console ───────────────────────────────────────────────────────
@pytest.fixture
async def console():
    store = InMemoryApiKeyStore()
    await store.upsert("north", "openai", "tenant-key", is_valid=True)
    await store.upsert("north", "xai", "refused-key", is_valid=False)
    return store


async def test_the_view_reads_the_key_the_tenant_saved(console):
    view = ApiKeySecrets(console)
    assert await view.get("north", "openai_key") == await view.get("north", "openai") == "tenant-key"
    assert await view.get("south", "openai_key") is None
    assert await choose(secrets=view) == KeyChoice("tenant-key", TENANT)


async def test_a_key_is_rejected_only_when_the_provider_said_so(console):
    view = ApiKeySecrets(console)
    assert await view.rejected("north", "xai_key") is await view.rejected("north", "xai") is True
    assert await view.rejected("north", "openai_key") is False
    assert await view.rejected("north", "groq_key") is False, "no key is not a refused one"
    assert await view.rejected("south", "xai_key") is False


async def test_a_verdict_nobody_can_read_is_not_a_good_one(console, monkeypatch):
    async def down(tenant_id):
        raise ConnectionError("postgres://user:hunter@db refused")

    monkeypatch.setattr(console, "list_keys", down)
    with pytest.raises(KeyStoreUnavailableError) as caught:
        await ApiKeySecrets(console).rejected("north", "xai_key")
    assert str(caught.value) == "the key store did not list its keys (ConnectionError)"
    with pytest.raises(KeyStoreUnavailableError):
        await ApiKeySecrets(console, unreadable_is_not_rejected=1).rejected("north", "xai_key")
    lenient = ApiKeySecrets(console, unreadable_is_not_rejected=True)
    assert await lenient.rejected("north", "xai_key") is False


async def test_the_view_does_not_write(console):
    with pytest.raises(NotImplementedError):
        await ApiKeySecrets(console).set("north", "openai_key", "other-key")
    assert await console.get_key("north", "openai") == "tenant-key"
