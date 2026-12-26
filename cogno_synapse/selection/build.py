"""From a list of ``provider:model`` specs to one backend, each link with the key chosen for it.

:func:`build_backend` is :func:`~cogno_synapse.factory.create_backend` with the question of who pays
answered first (:mod:`~cogno_synapse.selection.keys`) and the answer written on what it returns
(:mod:`~cogno_synapse.selection.origins`). Which models, in which order, is the caller's.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, TypeVar

from cogno_homeo import CircuitBreaker, MetricsSink, RetryPolicy

from cogno_synapse.errors import MissingAPIKeyError
from cogno_synapse.factory import create_backend
from cogno_synapse.fallback import FallbackBackend
from cogno_synapse.selection.keys import (
    TENANT, KeyChoice, KeyRules, SecretReader, _reaches_the_call, choose_key,
)
from cogno_synapse.selection.origins import stamp_origin

B = TypeVar("B")


def with_effort(backend: B, spec: str, efforts: "Optional[Mapping[str, str]]") -> B:
    """Set the reasoning effort ``efforts`` gives the model of ``spec``; returns the same object.

    ``efforts`` maps a model name, as the spec writes it after the prefix, to an effort. Only a backend
    that has a ``reasoning_effort`` and none set is touched: one given at construction, or by the
    environment, is the operator's. A model that is not in the table runs at the provider's default."""
    effort = (efforts or {}).get((spec or "").split(":", 1)[-1].strip())
    built: Any = backend
    if effort and hasattr(built, "reasoning_effort") and not built.reasoning_effort:
        built.reasoning_effort = effort
    return backend


def build_chosen(spec: str, choice: KeyChoice, *, efforts: "Optional[Mapping[str, str]]" = None,
                 base_url: str = "", any_answer_is_a_key: bool = False, **backend_kwargs: Any) -> Any:
    """The backend of ``spec`` with the key of ``choice``, and whose it is written on it.

    A choice that names the tenant as the payer and has no key of its own is a
    :class:`~cogno_synapse.errors.MissingAPIKeyError`: the factory would read the platform's key, and
    the record would say that the tenant paid. So is one whose key is blank or no text, or is for a
    provider whose backend takes none; ``any_answer_is_a_key`` lets those pass, as the rule of the same
    name in :class:`~cogno_synapse.selection.keys.KeyRules` does. **Unsafe**, armed by a literal ``True``.

    ``base_url`` is the address of a local model; empty, it is the factory's own default."""
    paid = (choice.api_key is not None if any_answer_is_a_key is True
            else _reaches_the_call(spec, choice.api_key))
    if choice.origin == TENANT and not paid:
        raise MissingAPIKeyError(
            f"Model '{spec}' is not the tenant's to pay: the choice has no key that would reach the call.")
    if base_url:
        backend_kwargs["base_url"] = base_url
    backend = with_effort(create_backend(spec, api_key=choice.api_key, **backend_kwargs), spec, efforts)
    return stamp_origin(backend, choice.origin)


async def build_backend(
    specs: Sequence[str],
    *,
    secrets: Optional[SecretReader],
    tenant_id: str,
    rules: KeyRules,
    efforts: "Optional[Mapping[str, str]]" = None,
    base_url: str = "",
    breaker: Optional[CircuitBreaker] = None,
    retry: Optional[RetryPolicy] = None,
    metrics: Optional[MetricsSink] = None,
    **backend_kwargs: Any,
) -> Any:
    """One spec → its backend; more → a :class:`~cogno_synapse.fallback.FallbackBackend` over them, in
    order, with ``breaker``, ``retry`` and ``metrics``.

    ``secrets``, ``tenant_id`` and ``rules`` have no default: they say who pays, for every link. A link
    nobody can pay for refuses the whole list, because a chain that quietly lost one is another chain.
    Raises what :func:`~cogno_synapse.selection.keys.choose_key` and the factory raise. The other
    keyword arguments go to ``create_backend``.

    ``metrics`` is cogno-homeo's sink: its ``record`` takes an ``AttemptRecord``, once per attempt of
    a call. A sink of another library whose method is also called ``record`` passes ``isinstance`` and
    counts the wrong thing."""
    links = list(specs)
    if isinstance(specs, str) or not all(isinstance(spec, str) for spec in links):
        raise TypeError("build_backend takes a list of model specs")
    if not links:
        raise ValueError("build_backend needs at least one model spec")
    backends = []
    for spec in links:
        choice = await choose_key(spec, secrets=secrets, tenant_id=tenant_id, rules=rules)
        backends.append(build_chosen(spec, choice, efforts=efforts, base_url=base_url,
                                     any_answer_is_a_key=rules.any_answer_is_a_key, **backend_kwargs))
    if len(backends) == 1:
        return backends[0]
    return FallbackBackend(backends, breaker=breaker, policy=retry, metrics=metrics)


__all__ = ["build_backend", "build_chosen", "with_effort"]
