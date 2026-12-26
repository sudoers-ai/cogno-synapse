"""A tenant's settings become the backends of its turn, each paid with the key in force that day."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest
from cogno_homeo import RetryPolicy

from cogno_synapse import FallbackBackend, MissingAPIKeyError, ModelLadder
from cogno_synapse.selection import (
    PLATFORM, TENANT, Climb, KeyStoreUnavailableError, ModelRouter, StageKnobs, leaf_origins,
    resolve_specs, resolve_temperatures,
)

from ._selection import RULES, Store, environment  # noqa: F401 - a fixture

STAGES = {
    "read": StageKnobs(("read_model", "any_model"), ("read_heat", "any_heat"), json=True),
    "act": StageKnobs(("act_model", "any_model"), ("act_heat", "any_heat")),
    "check": StageKnobs(("check_model", "any_model"), json=True),
    "second_look": StageKnobs(("second_model",)),
}
PLATFORM_MAY = replace(RULES, platform_pays_without_key=True)


@pytest.fixture(autouse=True)
def platform(environment):  # noqa: F811
    environment("openai", "anthropic", "xai")


def router(secrets=None, **more):
    return ModelRouter(secrets, **{"stages": STAGES, "rules": RULES, **more})


def link(backend):
    """The backend under the retry wrapper."""
    assert isinstance(backend, FallbackBackend) and len(backend.backends) == 1
    return backend.backends[0]


# ── the settings ──────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("routing,specs", [
    ({"any_model": "ollama:a"}, {"read": "ollama:a", "act": "ollama:a", "check": "ollama:a"}),
    ({"any_model": "ollama:a", "act_model": "openai:b"},
     {"read": "ollama:a", "act": "openai:b", "check": "ollama:a"}),
    ({"second_model": "ollama:c"}, {"second_look": "ollama:c"}),     # it has no general setting
    ({"act_model": 5}, {"act": "5"}), ({"act_model": 0, "any_model": False}, {}),
    ({}, {}), (None, {}), ({"elsewhere": "ollama:a"}, {}),
    *(({"act_model": said, "any_model": said}, {})
      for said in (None, "", "__inherit__", "inherit", "default")),
    ({"act_model": "inherit", "any_model": "ollama:a", "read_model": "x", "check_model": "y"},
     {"read": "x", "act": "ollama:a", "check": "y"}),
])
def test_the_finest_setting_that_says_something_wins(routing, specs):
    assert resolve_specs(routing, STAGES) == specs


@pytest.mark.parametrize("said,number", [
    (0.4, 0.4), ("0.35", 0.35), (0, 0.0), (9, 2.0), (-1, 0.0), (float("inf"), 2.0),
    # not a number: the next setting is read
    ("hot", 0.7), (None, 0.7), ("inherit", 0.7), (float("nan"), 0.7), ("nan", 0.7), (10 ** 400, 0.7),
], ids=lambda v: str(v)[:6])
def test_a_temperature_is_a_number_between_zero_and_two(said, number):
    found = resolve_temperatures({"act_heat": said, "any_heat": 0.7}, STAGES)
    assert found == {"read": 0.7, "act": number}


def test_no_temperature_is_no_answer():
    assert resolve_temperatures({"act_heat": "hot"}, STAGES) == resolve_temperatures(None, STAGES) == {}


@pytest.mark.parametrize("routing", [{"act_model": ["ollama:a"]}, {"act_model": {"a": 1}}], ids=repr)
def test_a_list_is_no_setting(routing):
    with pytest.raises(TypeError):
        resolve_specs(routing, STAGES)
    with pytest.raises(TypeError):
        resolve_temperatures({"act_heat": routing["act_model"], "any_heat": 0.7}, STAGES)


@pytest.mark.parametrize("broken", [
    lambda: StageKnobs("act_model"), lambda: StageKnobs((1,)), lambda: StageKnobs((), "act_heat"),
    lambda: Climb("act", "LOW", "LOW"), lambda: Climb("act", ("LOW",), "LOW", knobs="ceiling")],
    ids=["models", "numbers", "temperatures", "bands", "knobs"])
def test_a_text_is_not_a_tuple_of_names(broken):
    with pytest.raises(TypeError, match="tuple of names"):
        broken()


def test_what_decides_a_stage_does_not_change_after_it_is_made():
    with pytest.raises(FrozenInstanceError):
        STAGES["act"].models = ("other_model",)
    with pytest.raises(FrozenInstanceError):
        CLIMB.ceiling = "TOP"


@pytest.mark.parametrize("bands,ceiling", [(("LOW", "HIGH"), "TOP"), (("low", "HIGH"), "HIGH"), ((), "")])
def test_the_ceiling_is_one_of_the_bands(bands, ceiling):
    with pytest.raises(ValueError, match="upper-case"):
        Climb("act", bands, ceiling)


# ── the backends of a turn ────────────────────────────────────────────────────────────────────
async def test_each_stage_gets_its_model_its_temperature_and_its_format():
    retry = RetryPolicy(max_retries=1)
    found = await router(retry=retry, base_url="http://box.example:1").backends_for(
        "north", {"any_model": "ollama:a", "act_model": "ollama:b", "act_heat": 0.6})
    built = {stage: (link(b).model, link(b).temperature, link(b).format) for stage, b in found.items()}
    assert built == {"read_backend": ("a", 0.0, "json"), "act_backend": ("b", 0.6, None),
                     "check_backend": ("a", 0.0, "json")}
    assert found["read_backend"] is found["check_backend"], "one client for one model"
    assert found["act_backend"]._policy is retry
    assert link(found["act_backend"]).base_url == "http://box.example:1"
    assert await router().backends_for("north", {}) == await router().backends_for("north", None) == {}
    plain = await router().backends_for("north", {"act_model": "ollama:b"})
    assert link(plain["act_backend"]).base_url == "http://localhost:11434"


async def test_a_cloud_stage_is_on_the_tenants_key_and_has_no_format():
    found = await router(Store(openai="tenant-key"), efforts={"thinker": "low"}).backends_for(
        "north", {"check_model": "openai:thinker"})
    backend = link(found["check_backend"])
    assert (backend.api_key, backend.key_origin, backend.reasoning_effort) == ("tenant-key", TENANT, "low")
    assert not hasattr(backend, "format") and found["check_backend"]._policy is None


@pytest.mark.parametrize("secrets,tenant_id,error", [
    (Store(), "north", MissingAPIKeyError), (None, "north", MissingAPIKeyError),
    (Store(openai="tenant-key"), "", MissingAPIKeyError),
    (Store(OSError()), "north", KeyStoreUnavailableError)],
    ids=["no key", "no store", "no tenant", "down"])
async def test_a_stage_nobody_pays_for_refuses_the_turn(secrets, tenant_id, error):
    with pytest.raises(error):
        await router(secrets).backends_for(tenant_id, {"any_model": "ollama:a", "act_model": "openai:b"})


def test_the_rules_have_no_default():
    with pytest.raises(TypeError, match="rules"):
        ModelRouter(Store(), stages=STAGES)


async def test_one_turn_reads_the_key_of_a_model_once():
    store = Store(openai="tenant-key")
    await router(store).backends_for("north", {"any_model": "openai:a", "read_heat": 0.3})
    assert store.asked == [("north", "openai_key")]


# ── the key in force ──────────────────────────────────────────────────────────────────────────
ROUTING = {"act_model": "openai:a"}


async def act(it, tenant_id="north"):
    return (await it.backends_for(tenant_id, ROUTING))["act_backend"]


async def test_the_client_is_kept_while_the_key_is_the_same():
    it = router(Store(openai="tenant-key"))
    assert await act(it) is await act(it)


async def test_a_tenant_that_replaces_its_key_stops_spending_the_old_one():
    store = Store(openai="old-key")
    it = router(store)
    before = await act(it)
    store.keys["openai"] = "new-key"
    after = await act(it)
    assert (link(before).api_key, link(after).api_key) == ("old-key", "new-key")
    assert await act(it) is after


async def test_a_tenant_that_removes_its_key_stops_paying():
    store = Store(openai="tenant-key")
    it = router(store)
    await act(it)
    del store.keys["openai"]
    with pytest.raises(MissingAPIKeyError):
        await act(it)


async def test_a_tenant_that_adds_its_first_key_stops_spending_the_platforms():
    store = Store()
    it = router(store, rules=PLATFORM_MAY)
    assert leaf_origins(await act(it)) == [("a", PLATFORM)]
    store.keys["openai"] = "tenant-key"
    assert (link(await act(it)).api_key, leaf_origins(await act(it))) == ("tenant-key", [("a", TENANT)])


async def test_a_store_that_goes_down_does_not_serve_the_client_of_before():
    store = Store(openai="tenant-key")
    it = router(store)
    await act(it)
    store.failure = OSError()
    with pytest.raises(KeyStoreUnavailableError):
        await act(it)


async def test_the_first_key_is_kept_only_when_asked_for_by_name():
    store = Store(openai="old-key")
    kept, read = router(store, keep_first_key=True), router(store, keep_first_key=1)
    first = await act(kept)
    await act(read)
    store.keys["openai"], store.failure = "new-key", None
    asked = len(store.asked)
    assert await act(kept) is first and len(store.asked) == asked
    assert link(await act(read)).api_key == "new-key"


class Everybody(Store):
    """Every tenant has a key, and it says whose it is."""
    async def get(self, tenant_id, key):
        return f"key-of-{tenant_id}"


@pytest.mark.parametrize("keep", [False, True])
async def test_a_client_is_never_shared_between_tenants(keep):
    it = router(Everybody(), keep_first_key=keep)
    assert [link(await act(it, tenant)).api_key for tenant in ("north", "south", "north")] == [
        "key-of-north", "key-of-south", "key-of-north"]


async def test_one_model_name_under_two_providers_is_two_clients():
    it = router(Store(openai="tenant-key", xai="other-key"), keep_first_key=True)
    found = [link((await it.backends_for("north", {"act_model": spec}))["act_backend"])
             for spec in ("openai:a", "xai:a")]
    assert [(b.api_key, b.base_url) for b in found] == [
        ("tenant-key", None), ("other-key", "https://api.x.ai/v1")]


async def test_one_model_with_another_format_or_temperature_is_another_client():
    it = router()
    found = await it.backends_for("north", {"any_model": "ollama:a", "second_model": "ollama:a",
                                            "any_heat": 0.6})
    assert {stage: (link(b).format, link(b).temperature) for stage, b in found.items()} == {
        "read_backend": ("json", 0.6), "act_backend": (None, 0.6), "check_backend": ("json", 0.0),
        "second_look_backend": (None, 0.0)}


# ── the cache ─────────────────────────────────────────────────────────────────────────────────
async def test_the_cache_keeps_the_clients_used_last():
    it = router(cache_size=2)

    async def model(name):
        return (await it.backends_for("north", {"act_model": f"ollama:{name}"}))["act_backend"]

    a, b = await model("a"), await model("b")
    assert await model("a") is a
    await model("c")                                             # b was used least recently
    assert await model("a") is a and await model("b") is not b
    assert len(it._built) == 2


@pytest.mark.parametrize("size", [0, -1, None, True, 1.5, "9", float("inf")], ids=repr)
def test_the_cache_has_a_size(size):
    with pytest.raises(ValueError, match="cache_size"):
        router(cache_size=size)


@pytest.mark.parametrize("keep", [False, True])
async def test_two_turns_at_once_do_not_break_each_other(keep):
    """The store answers after the other turn has filled, and emptied, the only place in the cache."""
    class Slow(Store):
        async def get(self, tenant_id, key):
            await asyncio.sleep(0)
            return await super().get(tenant_id, key)

    it = router(Slow(openai="tenant-key", anthropic="other-key"), cache_size=1, keep_first_key=keep)
    turns = [it.backends_for("north", {"act_model": spec}) for spec in ("openai:a", "anthropic:b") * 4]
    found = [link(turn["act_backend"]).api_key for turn in await asyncio.gather(*turns)]
    assert found == ["tenant-key", "other-key"] * 4


async def test_two_first_turns_at_once_keep_the_key_read_last():
    class Changing(Store):
        """The key is replaced while two first turns are reading it; the second answer is the newer."""
        async def get(self, tenant_id, key):
            self.asked.append((tenant_id, key))
            mine = len(self.asked)
            await asyncio.sleep(0)
            return f"key-{mine}"

    for keep in (False, True):
        it = router(Changing(), keep_first_key=keep)
        assert [link(b).api_key for b in await asyncio.gather(act(it), act(it))] == ["key-1", "key-2"]
        assert link(await act(it)).api_key == ("key-2" if keep else "key-3")


async def test_two_first_turns_at_once_with_one_key_share_one_client():
    class Slow(Store):
        async def get(self, tenant_id, key):
            await asyncio.sleep(0)
            return await super().get(tenant_id, key)

    it = router(Slow(openai="tenant-key"), keep_first_key=True)
    one, other = await asyncio.gather(act(it), act(it))
    assert one is other


# ── the climb ─────────────────────────────────────────────────────────────────────────────────
CLIMB = Climb(stage="act", bands=("LOW", "MIDDLE", "HIGH", "TOP"), ceiling="MIDDLE",
              knobs=("ceiling", "old_ceiling"), metadata_key="turn_ceiling")
LADDER = ModelLadder({"providers": {
    "openai": {"tiers": ["s", "m", "l"], "routing": {"LOW": "s", "MIDDLE": "l", "HIGH": "m", "TOP": "l"}},
    "xai": {"tiers": ["s"], "routing": {"HIGH": "elsewhere"}},
    "ollama": {"tiers": ["s", "m"], "routing": {"HIGH": "m"}}}})


def turn(band, ceiling=None):
    return SimpleNamespace(id_result=SimpleNamespace(complexity=band),
                           metadata={"turn_ceiling": ceiling} if ceiling else {})


async def escalator(routing=None, *, secrets=None, allow=True, climb=CLIMB, **more):
    it = router(secrets or Store(openai="tenant-key", xai="tenant-key"), climb=climb,
                rules=more.pop("rules", RULES))
    return await it.escalator_for("north", {"act_model": "openai:s", **(routing or {})}, allow=allow,
                                  ladder=LADDER, **more)


def climbed(backend):
    return backend and link(backend).model


@pytest.mark.parametrize("band,turns,tenants,model", [
    ("HIGH", None, None, None), ("TOP", None, None, None),          # nobody raised the ceiling
    ("HIGH", None, "TOP", "m"), ("TOP", None, "top", "l"), ("high", None, "HIGH", "m"),
    ("TOP", None, "HIGH", None),                                    # above the tenant's
    ("TOP", "TOP", "HIGH", "l"), ("HIGH", "LOW", "TOP", None),      # the turn's own wins, both ways
    ("HIGH", "HIGH", None, "m"),
    ("HIGH", "SKY", "TOP", None), ("HIGH", None, "SKY", None),      # no band: the default ceiling
    ("LOW", None, "TOP", None), ("MIDDLE", None, "TOP", None),      # served, so it never climbs
    ("", None, "TOP", None), (None, None, "TOP", None), ("SKY", None, "TOP", None),
])
async def test_a_turn_climbs_as_far_as_its_ceiling(band, turns, tenants, model):
    escalate = await escalator({"ceiling": tenants} if tenants else {})
    assert climbed(escalate(turn(band, turns), "act")) == model


async def test_only_the_climbing_stage_climbs_and_a_bare_turn_does_not():
    escalate = await escalator({"old_ceiling": "TOP"})
    assert escalate(turn("TOP"), "read") is None
    assert escalate(SimpleNamespace(), "act") is None
    without = SimpleNamespace(id_result=SimpleNamespace(complexity="TOP"), metadata=None)
    assert climbed(escalate(without, "act")) == "l"
    del without.metadata
    assert climbed(escalate(without, "act")) == "l"


async def test_the_floor_is_the_model_of_the_tenant():
    escalate = await escalator({"act_model": "openai:m", "ceiling": "TOP", "act_heat": 0.6})
    assert escalate(turn("HIGH"), "act") is None, "the target is the floor itself"
    top = link(escalate(turn("TOP"), "act"))
    assert (top.model, top.temperature, top.api_key, top.key_origin) == ("l", 0.6, "tenant-key", TENANT)
    cool = await escalator({"ceiling": "TOP"})
    assert link(cool(turn("TOP"), "act")).temperature == 0.0


@pytest.mark.parametrize("routing", [
    {"act_model": "openai:l"}, {"act_model": "xai:s"}, {"act_model": "openai:unknown"},
    {"act_model": "ollama:s"}, {"act_model": "s"}, {"act_model": None}, {"act_model": "gemini:s"},
    {"act_model": "openai:s:x"}],
    ids=["the top", "a target off the rungs", "a floor off the rungs", "local", "bare", "unset",
         "no catalog", "two colons"])
async def test_nothing_to_climb_to_is_no_escalator(routing):
    assert await escalator(routing) is None


@pytest.mark.parametrize("allow", [False, None, 1, "true"], ids=repr)
async def test_the_permission_is_a_literal_true(allow):
    assert await escalator(allow=allow) is None


async def test_a_router_with_no_climb_has_no_escalator():
    it = router(Store(openai="tenant-key"))
    assert await it.escalator_for("north", {"act_model": "openai:s"}, allow=True, ladder=LADDER) is None
    assert await router(climb=CLIMB).escalator_for("north", None, allow=True, ladder=LADDER) is None
    with pytest.raises(TypeError, match="allow"):
        await router().escalator_for("north", {}, ladder=LADDER)


async def test_the_stronger_model_is_paid_by_the_same_rule():
    with pytest.raises(MissingAPIKeyError):
        await escalator(secrets=Store())
    with pytest.raises(KeyStoreUnavailableError):
        await escalator(secrets=Store(OSError()), rules=PLATFORM_MAY)
    paid = await escalator({"ceiling": "TOP"}, secrets=Store(), rules=PLATFORM_MAY)
    assert leaf_origins(paid(turn("TOP"), "act")) == [("l", PLATFORM)]


async def climbs_with(it, tenant_id):
    """The key the stronger model of ``tenant_id`` leaves with."""
    escalate = await it.escalator_for(tenant_id, {"act_model": "openai:s", "ceiling": "TOP"},
                                      allow=True, ladder=LADDER)
    return link(escalate(turn("TOP"), "act")).api_key


@pytest.mark.parametrize("keep", [False, True])
async def test_the_stronger_model_is_paid_by_the_tenant_of_the_turn(keep):
    it = router(Everybody(), climb=CLIMB, keep_first_key=keep)
    assert [await climbs_with(it, tenant) for tenant in ("north", "south", "north")] == [
        "key-of-north", "key-of-south", "key-of-north"]


async def test_the_stronger_model_is_on_the_key_in_force():
    store = Store(openai="old-key")
    it = router(store, climb=CLIMB)
    assert await climbs_with(it, "north") == "old-key"
    store.keys["openai"] = "new-key"
    assert await climbs_with(it, "north") == "new-key"


async def test_a_climb_is_told_and_one_that_cannot_be_told_does_not_happen(caplog):
    told = []
    escalate = await escalator({"ceiling": "HIGH"},
                               on_escalated=lambda ctx, stage: told.append((ctx, stage)))
    high = turn("HIGH")
    assert escalate(turn("TOP"), "act") is escalate(high, "read") is None and told == []
    assert climbed(escalate(high, "act")) == "m" and told == [(high, "act")]

    def broken(ctx, stage):
        raise OSError("quoting tenant-key")

    escalate = await escalator({"ceiling": "HIGH"}, on_escalated=broken)
    with caplog.at_level(logging.WARNING, logger="cogno_synapse"):
        assert escalate(high, "act") is None
    assert caplog.messages == ["event=selection_hook_failed error=OSError"]
