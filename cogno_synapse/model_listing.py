"""The LIVE list of a provider's models: does the model I am about to route to still exist?

Providers deactivate models. A configuration that names one keeps reading as valid, and fails on
every call from that day on. The provider itself publishes the answer, in a listing that costs
nothing to ask for. This module asks it once a day per key:

* :data:`LISTING` — the FREE ``GET`` that lists the models an account can use, per provider. A
  provider absent from it is never asked: nothing here makes a billed call.
* :func:`fetch_models` — that one request, and the model ids in it.
* :class:`LiveModels` — fetch once per (provider, key) and keep the answer for :data:`TTL_S`.
* :class:`Listing` — the answer, with a closed :data:`STATUSES`. Only ``live`` may refuse a
  model; every other status is **fail-open**: an outage of the listing is not evidence that a
  model is gone, so the caller keeps the list it has. A ``200`` that names no model at all is an
  outage too: read as live, it would refuse every model there is.

A key is never logged and never returned; the cache keys on a digest of it.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Mapping, Optional

import httpx

from cogno_synapse.key_probe import API_KEY_PROBES

log = logging.getLogger(__name__)

#: provider → its list-models URL. The URL is read from ``API_KEY_PROBES`` (the free listing IS the
#: key probe), so the fact has one home. The membership is this module's: providers that take a
#: Bearer key, answer in the OpenAI shape, and list the very ids a call uses. Anthropic has a
#: listing, but a routing id there is often an ALIAS the listing does not return, so a live model
#: would read as gone. A caller with another such provider passes its own table to
#: :class:`LiveModels`.
LISTING: "Mapping[str, str]" = {
    provider: API_KEY_PROBES[provider][0] for provider in ("openai", "groq")
}

#: How long one listing is good for: a day.
TTL_S = 86400.0

LIVE = "live"                    # the models are in ``models``
UNAVAILABLE = "unavailable"      # not a 200, the transport failed, or a 200 that names no model
NO_LISTING = "no_listing"        # the table has none for this provider
NO_KEY = "no_key"
STATUSES = (LIVE, UNAVAILABLE, NO_LISTING, NO_KEY)


@dataclass(frozen=True)
class Listing:
    """One provider's answer. ``status`` is one of :data:`STATUSES`; ``models`` is filled, and
    ``fetched_at`` set, only when it is ``live``."""

    provider: str
    status: str
    models: "frozenset[str]" = field(default_factory=frozenset)
    fetched_at: Optional[float] = None

    @property
    def live(self) -> bool:
        return self.status == LIVE

    def refuses(self, model: str) -> bool:
        """True ONLY when the listing is live and does not carry ``model`` — the one answer that
        may refuse. Everything else is fail-open."""
        return self.live and bool(model) and model not in self.models


async def fetch_models(url: str, key: str) -> "tuple[int, list[str]]":
    """``GET <url>`` with the key as a Bearer token; ``(status, [model ids])``, the ids empty on
    any status but 200. An entry whose id is not a string gives ``""``. Raises on a transport
    failure or a body that is not JSON (:class:`LiveModels` turns both into ``unavailable``, and
    a list with no id in it as well)."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(url, headers={"Authorization": f"Bearer {key}"})
    if resp.status_code != 200:
        return resp.status_code, []
    data = resp.json().get("data") or []
    ids = [m.get("id") for m in data if isinstance(m, Mapping)]
    return 200, [i if isinstance(i, str) else "" for i in ids]


class LiveModels:
    """A process's cache of live listings: one request per (provider, key) per ``ttl_s``.

    Only a live answer is kept, so an outage of the listing is asked about again on the next call.
    ``fetch`` and ``now`` are injectable (a test, a client of your own); ``listings`` replaces
    :data:`LISTING`.
    """

    def __init__(self, *, fetch: "Callable[[str, str], Awaitable[tuple[int, list[str]]]]" = fetch_models,
                 now: "Callable[[], float]" = time.time, ttl_s: float = TTL_S,
                 listings: "Optional[Mapping[str, str]]" = None) -> None:
        self.fetch = fetch
        self._now = now
        self._ttl = ttl_s
        self._listings = LISTING if listings is None else listings
        self._cache: "dict[tuple[str, str], Listing]" = {}

    async def listing(self, provider: str, key: str, *, refresh: bool = False) -> Listing:
        """The provider's models for this key; ``refresh=True`` asks again whatever the cache
        holds. Never raises: see :class:`Listing` for what each status means."""
        provider = (provider or "").strip().lower()
        if provider not in self._listings:
            return Listing(provider, NO_LISTING)
        if not key:
            return Listing(provider, NO_KEY)
        cache_key = (provider, hashlib.sha256(key.encode()).hexdigest()[:16])
        cached = self._cache.get(cache_key)
        now = self._now()
        if cached is not None and not refresh and cached.fetched_at is not None \
                and now - cached.fetched_at < self._ttl:
            return cached
        try:
            status, ids = await self.fetch(self._listings[provider], key)
        except Exception as exc:  # noqa: BLE001 — fail open
            log.warning("event=model_listing_unavailable provider=%s error=%s",
                        provider, type(exc).__name__)
            return Listing(provider, UNAVAILABLE)
        if status != 200:
            log.warning("event=model_listing_unavailable provider=%s status=%s", provider, status)
            return Listing(provider, UNAVAILABLE)
        models = frozenset(i for i in ids if isinstance(i, str) and i.strip())
        if not models:          # an empty answer is not «every model is gone»: never cached
            log.warning("event=model_listing_unavailable provider=%s status=%s", provider, "empty")
            return Listing(provider, UNAVAILABLE)
        result = Listing(provider, LIVE, models, now)
        self._cache[cache_key] = result
        return result


__all__ = ["LISTING", "TTL_S", "LIVE", "UNAVAILABLE", "NO_LISTING", "NO_KEY", "STATUSES",
           "Listing", "LiveModels", "fetch_models"]
