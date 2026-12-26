"""Which key a cloud call leaves with: the tenant's own, or the platform's. That is, who pays.

:func:`~cogno_synapse.factory.create_backend` takes a key, or reads the installation's from the
environment when it is given none. So a tenant's key that was not found, not read, or not asked for
turns into the platform's bill without a word. :func:`choose_key` answers before there is a backend,
and its answer has a name: :data:`TENANT`, :data:`PLATFORM`, or ``None`` for a local model.

The rule, with a :class:`KeyRules` that says nothing more than which keys the store keeps:

* a local model needs no key, and the store is not asked;
* a cloud model leaves with the key its tenant stored for that provider;
* no key, no tenant, no store, a store that fails or one that answers something that is not a key
  is a **refusal**, never the platform's key.

The platform pays where a field of :class:`KeyRules` says so by name. For a tenant that is known, that
is after the store answered ``None`` for every name of the provider, offered or not. No field makes it
pay for a store that was asked and could not be read; two unsafe ones, ``platform_pays_unasked`` and
``prefix_as_written``, make it pay for a call the store was not asked about.

What is chosen here is the key, and the environment may still add to it. The OpenAI SDK reads variables
of its own when it builds a client, and :class:`~cogno_synapse.openai_backend.OpenAIBackend` gives it
nothing for them, so they travel beside the TENANT's key too: ``OPENAI_ORG_ID`` and
``OPENAI_PROJECT_ID`` go as headers, to OpenAI and to every compatible provider, and
``OPENAI_BASE_URL`` is the address of ``openai:`` models. Recent versions also send the headers of
``OPENAI_CUSTOM_HEADERS``. An organisation that is not the key's own may get the call refused, so a
deployment that spends its tenants' keys leaves the four unset. The SDKs of the other providers may read variables of
their own, and none was checked for this note.

Nothing here logs, and no ``repr`` or exception of this module carries a key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Collection, Optional, Protocol

from cogno_synapse._obs import error_label
from cogno_synapse.api_keys import ApiKeyStore
from cogno_synapse.errors import MissingAPIKeyError, SynapseError
from cogno_synapse.factory import _EXTERNAL, openai_compatible_providers, parse_model_string

#: The provider charges the key the tenant stored.
TENANT = "tenant"
#: The provider charges the installation's own key, the one in its environment.
PLATFORM = "platform"

#: Cloud providers whose backend takes no key and reads the credentials of the process by itself: a
#: value stored for one of them never reaches the call.
_READS_THE_ENVIRONMENT = frozenset({"bedrock"})


class KeyStoreUnavailableError(SynapseError):
    """The store that says who pays did not answer, or answered something that is not a key.

    Not the same as "this tenant has no key", and never treated as it: the call is refused. The
    message names the store's exception by its class; the exception itself is at ``__context__``."""


class SecretReader(Protocol):
    """The one read a key needs: ``get(tenant_id, "<provider>_key")`` → the value, or ``None``.

    ``None`` is the only way to say "there is no key", for a provider the store never heard of too."""

    async def get(self, tenant_id: str, key: str) -> Optional[str]: ...


def cloud_providers() -> "frozenset[str]":
    """Every provider prefix the factory charges somebody for. Any other prefix is a local model."""
    return frozenset(_EXTERNAL) | frozenset(openai_compatible_providers())


def _names(value: "Collection[str]", what: str) -> "frozenset[str]":
    names = frozenset(value)
    if isinstance(value, str) or not all(isinstance(name, str) for name in names):
        raise TypeError(f"{what} takes a collection of provider names")
    unknown = sorted(names - cloud_providers())
    if unknown:
        raise ValueError(f"{what} takes provider names as cloud_providers() writes them, not {unknown}")
    return names


@dataclass(frozen=True)
class KeyRules:
    """Under which name a tenant's key is stored, and when the platform may pay instead.

    ``offered`` — the providers the store keeps a key for, by name. Required: only the deployment
    knows it. Two names of one provider (``grok`` and ``xai``, ``kimi`` and ``moonshot``) spend one
    key: it is looked for under the name of the spec, and then under every other offered one.
    ``by_own_name`` — more providers to look for under their own name, although nobody offers them.

    Every name is one of :func:`cloud_providers`, letter by letter. Another one (``OpenAI``, a typing
    error, the key of a search engine kept in the same console) is a ``ValueError`` here: no spec would
    ever match it, and the key kept under it would never be found.

    The two switches under which the platform pays. Only a literal ``True`` arms them:

    * ``platform_pays_without_key`` — the tenant is known, the store answered, and it has no key. The
      store is then asked for every name of the provider, the ones nobody offers too: a key found there
      is the tenant's, and it is spent;
    * ``platform_pays_without_tenant`` — there is no store or no ``tenant_id``, so nobody can say
      whose call it is. Such a call is recorded as ``None``, "not measured".

    The last four make the answer less true, and a new deployment leaves them alone:

    * ``platform_pays_unasked`` — **unsafe**: under ``platform_pays_without_key``, the store is asked for
      the names in the two lists and no other. A provider that is in neither is charged to the platform
      while the store is down, or while the tenant's key for it is there;
    * ``any_answer_is_a_key`` — **unsafe**: whatever the store answers, except ``None``, counts as the
      tenant's key. With an empty value, or with a provider whose backend takes no key, the call leaves
      with the platform's key and the record says that the tenant paid;
    * ``prefix_as_written`` — **unsafe**: the prefix is compared letter by letter, while the factory
      reads it in any case. ``OpenAI:…`` then finds no key of the tenant, and nothing records it; a
      local model named ``openai`` is recorded as a cloud one;
    * ``unrecorded`` — providers whose calls are recorded as ``None`` whoever pays."""

    offered: "Collection[str]"
    by_own_name: "Collection[str]" = ()
    platform_pays_without_key: bool = False
    platform_pays_without_tenant: bool = False
    platform_pays_unasked: bool = False
    any_answer_is_a_key: bool = False
    prefix_as_written: bool = False
    unrecorded: "Collection[str]" = ()

    def __post_init__(self) -> None:
        for name in ("offered", "by_own_name", "unrecorded"):
            object.__setattr__(self, name, _names(getattr(self, name), name))


@dataclass(frozen=True)
class KeyChoice:
    """What a call leaves with. ``api_key`` is the tenant's value, or ``None``: the factory then reads
    the environment (``origin`` is :data:`PLATFORM`, or ``None`` when nobody can say) or needs no key
    at all (a local model). With :data:`TENANT` there is always a key. The value is not in the
    ``repr``."""

    api_key: Optional[str] = field(default=None, repr=False)
    origin: Optional[str] = None


def _is_a_key(value: Any) -> bool:
    """Is ``value`` something a provider can be sent as a key? Text, and not blank."""
    return isinstance(value, str) and bool(value.strip())


def _reaches_the_call(spec: str, key: Any) -> bool:
    """Would a call to ``spec`` leave with ``key``? Not when it is no key, and not when the backend of
    ``spec`` takes none."""
    return _is_a_key(key) and parse_model_string(spec)[0] not in _READS_THE_ENVIRONMENT


def _provider(spec: str, rules: KeyRules) -> str:
    return spec.split(":", 1)[0] if rules.prefix_as_written is True else parse_model_string(spec)[0]


def _recorded(provider: str, origin: str, rules: KeyRules) -> Optional[str]:
    return origin if provider in cloud_providers() and provider not in rules.unrecorded else None


def _aliases(provider: str) -> "list[str]":
    """The other names of ``provider``, in alphabetical order. They are read from the factory's own
    table: the providers whose key is in the same environment variable."""
    table = openai_compatible_providers()
    return [name for name in sorted(table)
            if name != provider and provider in table and table[name][1] == table[provider][1]]


def _places(provider: str, rules: KeyRules) -> "list[str]":
    """Every name a tenant's key for ``provider`` may be stored under: its own, then its aliases."""
    own = [provider] if provider in rules.offered or provider in rules.by_own_name else []
    return own + [name for name in _aliases(provider) if name in rules.offered]


def key_slot(provider: str, rules: KeyRules) -> Optional[str]:
    """The provider name a tenant's key for ``provider`` is stored under, or ``None``: there is no
    place for one. With two places it is the first :func:`choose_key` asks for: the provider's own
    name, or the first alias in alphabetical order."""
    return next(iter(_places(provider, rules)), None)


async def _stored(secrets: SecretReader, tenant_id: str, slot: str, rules: KeyRules) -> Any:
    """The tenant's value for ``slot``, or ``None``. Raises when there is no telling."""
    try:
        value: Any = await secrets.get(tenant_id, f"{slot}_key")
    except Exception as exc:  # noqa: BLE001 - whatever it was, nobody knows whether there is a key
        raise KeyStoreUnavailableError(
            f"the key store did not answer for '{slot}' ({error_label(exc)})") from None
    if value is None or rules.any_answer_is_a_key is True:
        return value
    if not _is_a_key(value):
        raise KeyStoreUnavailableError(f"what the key store holds for '{slot}' is not a key")
    return value


async def choose_key(spec: str, *, secrets: Optional[SecretReader], tenant_id: str,
                     rules: KeyRules) -> KeyChoice:
    """The key a call of ``tenant_id`` to ``spec`` leaves with, and who is charged for it.

    Raises :class:`~cogno_synapse.errors.MissingAPIKeyError` when the tenant has no key and ``rules``
    do not let the platform pay, and :class:`KeyStoreUnavailableError` when the store cannot be read,
    whatever ``rules`` say. Whether the platform HAS a key is the factory's question, not this one's."""
    provider, cloud = _provider(spec, rules), cloud_providers()
    if provider not in cloud and parse_model_string(spec)[0] not in cloud:
        return KeyChoice()
    if secrets is None or not tenant_id:
        if rules.platform_pays_without_tenant is not True:
            raise MissingAPIKeyError(
                f"Model '{spec}' needs a tenant's own key, and there is no key store or no tenant_id.")
        return KeyChoice()
    names = _places(provider, rules)
    if rules.platform_pays_without_key is True and rules.platform_pays_unasked is not True:
        names += [name for name in (provider, *_aliases(provider)) if name in cloud and name not in names]
    key = None
    for slot in names:
        key = await _stored(secrets, tenant_id, slot, rules)
        if key is not None:
            break
    if key is not None:
        if provider in _READS_THE_ENVIRONMENT and rules.any_answer_is_a_key is not True:
            raise MissingAPIKeyError(
                f"Model '{spec}' takes no key: the one the tenant stored would never reach the call.")
        return KeyChoice(key, _recorded(provider, TENANT, rules))
    if rules.platform_pays_without_key is not True:
        raise MissingAPIKeyError(f"Model '{spec}' needs the tenant's own key, and there is none.")
    return KeyChoice(None, _recorded(provider, PLATFORM, rules))


def platform_origin(spec: str, rules: KeyRules) -> Optional[str]:
    """The record of a backend the platform builds for itself, with no tenant in sight:
    :data:`PLATFORM` for a cloud model, ``None`` for a local one."""
    return _recorded(_provider(spec, rules), PLATFORM, rules)


class ApiKeySecrets:
    """A :class:`SecretReader` over an :class:`~cogno_synapse.api_keys.ApiKeyStore`: the keys a tenant
    saved in a console are the ones its calls spend, with no second copy. It only reads.

    ``unreadable_is_not_rejected`` changes :meth:`rejected` alone: with a literal ``True`` a store that
    cannot be read answers "not rejected". **Unsafe**: a key the provider refused is then used while
    the store is down."""

    def __init__(self, api_keys: ApiKeyStore, *, unreadable_is_not_rejected: bool = False) -> None:
        self._api_keys = api_keys
        self._unreadable_is_not_rejected = unreadable_is_not_rejected

    async def get(self, tenant_id: str, key: str) -> Optional[str]:
        return await self._api_keys.get_key(tenant_id, key.removesuffix("_key"))

    async def rejected(self, tenant_id: str, key: str) -> bool:
        """Did the provider refuse the key saved under ``key``? ``True`` only for a saved key whose
        last verdict is ``is_valid=False``; no key at all is not a refusal.

        A store that records ``False`` for a key nobody probed reads as refused here too: probe a key
        when it is saved. :func:`choose_key` does not ask this: a key the tenant saved and the provider
        refuses is an error of that call, not a reason for the platform to pay."""
        try:
            records = await self._api_keys.list_keys(tenant_id)
        except Exception as exc:  # noqa: BLE001 - an unreadable verdict is no verdict
            if self._unreadable_is_not_rejected is True:
                return False
            raise KeyStoreUnavailableError(
                f"the key store did not list its keys ({error_label(exc)})") from None
        provider = key.removesuffix("_key")
        return any(rec.provider == provider and rec.is_valid is False for rec in records)

    async def set(self, tenant_id: str, key: str, value: str) -> None:
        """Always raises: a key is saved through the store, with its verdict."""
        raise NotImplementedError("ApiKeySecrets only reads: save a key through the ApiKeyStore")


__all__ = ["ApiKeySecrets", "KeyChoice", "KeyRules", "KeyStoreUnavailableError", "PLATFORM",
           "SecretReader", "TENANT", "choose_key", "cloud_providers", "key_slot", "platform_origin"]
