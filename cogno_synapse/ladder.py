"""A provider's models in order, and which one a turn of a given complexity takes.

The transport says nothing about which model to use, and neither does this module: it READS a
catalog the caller passes, and ships none. A model list, its order and its targets are a
deployment's own, and they age with the providers' prices::

    {"providers": {"openai": {"tiers":   ["small-model", "middle-model", "large-model"],
                              "routing": {"LOW": "small-model", "EXPERT": "large-model"}}}}

* ``tiers`` — the rungs, lowest first. What «lower» means is the catalog's: a list sorted by price
  is not a ranking of capability.
* ``routing`` — the model of each complexity band. The bands are upper-case names; the catalog
  chooses them. A target need not be one of the ``tiers``.

Every other key of a catalog is ignored, so one document can serve a console as well. A provider or
a band that is not there answers with an empty list or ``None``, never with a guess.
"""

from __future__ import annotations

from typing import Mapping, Optional


class ModelLadder:
    """The questions a router asks of a catalog. It holds the catalog and reads it on every call."""

    def __init__(self, catalog: Mapping) -> None:
        self._providers: Mapping = catalog.get("providers", {})

    def tiers(self, provider: str) -> "list[str]":
        """``provider``'s rungs, lowest first; a new list each time, ``[]`` if it has none."""
        cfg = self._providers.get(provider) or {}
        return list(cfg.get("tiers", []))

    def route_for(self, provider: str, complexity: str) -> Optional[str]:
        """The model ``provider``'s catalog gives a complexity band (any case), or ``None``."""
        cfg = self._providers.get(provider) or {}
        return (cfg.get("routing") or {}).get((complexity or "").upper())

    def next_tier(self, provider: str, model: str) -> Optional[str]:
        """The rung right above ``model``; ``None`` at the top and for a model that is not on it."""
        tiers = self.tiers(provider)
        if model in tiers:
            i = tiers.index(model)
            if i + 1 < len(tiers):
                return tiers[i + 1]
        return None


__all__ = ["ModelLadder"]
