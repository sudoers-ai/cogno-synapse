"""The keys a deployment's tenants bring (BYOK): the store's port, its record, and the mask.

:mod:`cogno_synapse.key_probe` answers *does this key work?*; this module is what a deployment
keeps once it knows:

* :class:`ApiKeyStore` — the port: one key per (tenant, provider). The listing gives the public
  half (:class:`ApiKeyRecord`); :meth:`ApiKeyStore.get_key` is the ONE read that returns a value,
  for the call that spends it.
* :class:`InMemoryApiKeyStore` — the reference implementation, for development and tests. It holds
  the value in plain text and forgets it with the process.
* :func:`mask_key` — the display hint. The value itself is for the provider, never for a screen.
* :func:`key_validator` — one ``(provider, key) -> is it live?`` over
  :func:`~cogno_synapse.key_probe.probe_api_key` and the probes of your own.

What stays with the caller: a durable store and the encryption of its value column, which
providers a console offers, who may set a key, and the audit of it. A store records ``is_valid`` as
it is told and never calls a provider.

Nothing here logs, and no record, ``repr`` or exception of this module carries a key.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Mapping, Optional, Protocol, runtime_checkable

from cogno_synapse.key_probe import probe_api_key

#: ``(provider, api_key) -> is the key live?``, awaited when a key is saved.
ApiKeyValidator = Callable[[str, str], Awaitable[bool]]


def key_validator(
    own_probes: "Optional[Mapping[str, Callable[[str], Awaitable[bool]]]]" = None,
) -> ApiKeyValidator:
    """One validator for everything a console takes a key for.

    ``own_probes`` maps a provider's name to a probe of YOUR OWN, ``(api_key) -> bool``: a service
    :data:`~cogno_synapse.key_probe.API_KEY_PROBES` cannot describe (a search engine whose only
    authenticated call is a search, say). Every other provider goes to
    :func:`~cogno_synapse.key_probe.probe_api_key`. The names are matched without case or outer
    spaces, and the mapping is read once, here.

    An own probe is called as it is: its verdict is returned and its exception propagates. Give it
    the library's bias — ``False`` only for a blank key or one the provider rejected — and keep the
    key out of what it logs and raises."""
    own = {name.strip().lower(): probe for name, probe in (own_probes or {}).items()}

    async def validate(provider: str, api_key: str) -> bool:
        probe = own.get(str(provider or "").strip().lower())
        if probe is not None:
            return await probe(api_key)
        return await probe_api_key(provider, api_key)

    return validate


#: The shortest key the hint shows anything of. Seven characters are about a third of it.
_SHORTEST_SHOWN = 20


def mask_key(api_key: str) -> str:
    """The hint a screen may show: the first 3 characters and the last 4 (``abc…wxyz``).

    A key shorter than 20 characters shows none of them (``****``): seven would be too much of it."""
    if len(api_key) < _SHORTEST_SHOWN:
        return "****"
    return f"{api_key[:3]}…{api_key[-4:]}"


@dataclass(frozen=True)
class ApiKeyRecord:
    """What may be shown of a stored key: whose, for which provider, the :func:`mask_key` hint,
    the last verdict and when. Never the value."""

    tenant_id: str
    provider: str
    key_hint: str = ""
    is_valid: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    id: int = 0


@runtime_checkable
class ApiKeyStore(Protocol):
    """One key per (tenant, provider). Async, because a real adapter does I/O.

    ``upsert`` replaces the value and the verdict, and keeps ``id`` and ``created_at``; ``delete``
    says whether there was one; ``get_key`` returns the value, or ``None``. The order of
    ``list_keys`` is the adapter's. An adapter that outlives the process encrypts the value."""

    async def list_keys(self, tenant_id: str) -> "list[ApiKeyRecord]": ...
    async def upsert(self, tenant_id: str, provider: str, api_key: str,
                     *, is_valid: bool) -> ApiKeyRecord: ...
    async def delete(self, tenant_id: str, provider: str) -> bool: ...
    async def get_key(self, tenant_id: str, provider: str) -> Optional[str]: ...


class InMemoryApiKeyStore:
    """:class:`ApiKeyStore` in a dict: development and tests. The values are in plain text, in
    this process only. ``now`` is injectable."""

    def __init__(self, *, now: "Callable[[], float]" = time.time) -> None:
        self._now = now
        self._by_key: "dict[tuple[str, str], tuple[ApiKeyRecord, str]]" = {}   # → (record, value)
        self._seq = 0

    async def list_keys(self, tenant_id: str) -> "list[ApiKeyRecord]":
        return [rec for (tenant, _), (rec, _value) in self._by_key.items() if tenant == tenant_id]

    async def upsert(self, tenant_id: str, provider: str, api_key: str,
                     *, is_valid: bool) -> ApiKeyRecord:
        now = self._now()
        existing = self._by_key.get((tenant_id, provider))
        if existing is not None:
            created, key_id = existing[0].created_at, existing[0].id
        else:
            self._seq += 1
            created, key_id = now, self._seq
        rec = ApiKeyRecord(tenant_id=tenant_id, provider=provider, key_hint=mask_key(api_key),
                           is_valid=is_valid, created_at=created, updated_at=now, id=key_id)
        self._by_key[(tenant_id, provider)] = (rec, api_key)
        return rec

    async def delete(self, tenant_id: str, provider: str) -> bool:
        return self._by_key.pop((tenant_id, provider), None) is not None

    async def get_key(self, tenant_id: str, provider: str) -> Optional[str]:
        found = self._by_key.get((tenant_id, provider))
        return found[1] if found else None


__all__ = ["ApiKeyRecord", "ApiKeyStore", "ApiKeyValidator", "InMemoryApiKeyStore",
           "key_validator", "mask_key"]
