"""The ladder reads the catalog it is given, and answers nothing the catalog does not say."""

from __future__ import annotations

import pytest

from cogno_synapse import ModelLadder

CATALOG = {
    "providers": {
        "north": {
            "tiers": ["n-small", "n-middle", "n-large"],
            "routing": {"LOW": "n-small", "HIGH": "n-large", "EXPERT": "n-elsewhere"},
            "note": "a key the ladder does not read",
        },
        "south": {"tiers": ["s-only"]},
        "west": {"routing": {"LOW": "w-one"}},
        "east": None,
    },
    "embeddings": {"north": ["n-vectors"]},
}


@pytest.fixture
def ladder() -> ModelLadder:
    return ModelLadder(CATALOG)


@pytest.mark.parametrize("provider,tiers", [
    ("north", ["n-small", "n-middle", "n-large"]),
    ("south", ["s-only"]),
    ("west", []), ("east", []), ("nobody", []),
])
def test_the_rungs_come_in_the_catalogs_order(ladder, provider, tiers):
    assert ladder.tiers(provider) == tiers


def test_the_list_handed_out_is_a_copy(ladder):
    ladder.tiers("north").clear()
    assert ladder.tiers("north") == ["n-small", "n-middle", "n-large"]


@pytest.mark.parametrize("provider,band,model", [
    ("north", "LOW", "n-small"),
    ("north", "high", "n-large"),            # any case
    ("north", "EXPERT", "n-elsewhere"),      # a target need not be a rung
    ("north", "MEDIUM", None),
    ("north", "", None), ("north", None, None),
    ("south", "LOW", None), ("east", "LOW", None), ("nobody", "LOW", None),
])
def test_a_band_gives_the_catalogs_model_or_nothing(ladder, provider, band, model):
    assert ladder.route_for(provider, band) == model


@pytest.mark.parametrize("provider,model,above", [
    ("north", "n-small", "n-middle"),
    ("north", "n-middle", "n-large"),
    ("north", "n-large", None),              # the top
    ("north", "n-elsewhere", None),          # routed to, and not a rung
    ("south", "s-only", None),
    ("nobody", "n-small", None),
])
def test_the_next_rung_is_the_one_right_above(ladder, provider, model, above):
    assert ladder.next_tier(provider, model) == above


def test_the_library_ships_no_catalog():
    """No default stands in for a missing one: an empty catalog is an empty ladder."""
    with pytest.raises(TypeError):
        ModelLadder()                        # type: ignore[call-arg]
    for empty in ({}, {"providers": {}}):
        assert ModelLadder(empty).tiers("openai") == []
        assert ModelLadder(empty).route_for("openai", "LOW") is None


def test_a_catalog_edited_in_place_is_read_as_it_is_now():
    catalog = {"providers": {"north": {"tiers": ["a"]}}}
    ladder = ModelLadder(catalog)
    catalog["providers"]["north"]["tiers"].append("b")
    assert ladder.next_tier("north", "a") == "b"
