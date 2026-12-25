"""Which outage is this exception? — what a provider's refusal means, read off a failed call.

A backend raises whatever its SDK raised (``cogno_synapse.errors`` types only the auth case), and
``_obs`` knows one more thing about it: whether the status is worth a retry. This module answers
two questions neither does, and patience does not help with either:

* :func:`no_credit_refusal` — has the provider refused for MONEY? That is an operator's action
  (add credit, or route elsewhere), and it arrives on the same 429 as a rate limit, which clears
  on its own.
* :func:`unavailable_class` — does the provider no longer serve this MODEL? A model that was
  deactivated fails every call that names it until somebody changes the name.

It reads the whole chain. The error that matters is rarely the outermost one: a pipeline that runs
two calls in a ``TaskGroup`` sees ``ExceptionGroup: unhandled errors in a TaskGroup (1
sub-exception)``, a line that is true and says nothing.

**The provider's text never comes out**, because it can quote the prompt, a request id or an
organisation: what is returned is a marker from a closed list, or the name of a class. Both are
safe on a log line and on a status page. Nothing
here logs, and nothing here decides what to do about it.
"""

from __future__ import annotations

import re
from typing import Any, Optional

# The providers' own machine-readable billing fields, lowercased. NOT English prose from the
# `message`, except for two sentences that are fixed in the vendors' payloads.
#
# "quota exceeded" is deliberately ABSENT: Gemini says exactly that for a plain rate limit, and a
# marker that fires on a busy provider reports an outage that is not happening.
_BILLING_MARKERS = (
    "insufficient_quota",           # OpenAI  error.type
    "credit_balance_exhausted",     # OpenAI  error.code
    "billing_hard_limit_reached",   # OpenAI  error.code (legacy)
    "no credits remaining",         # OpenAI  error.message
    "credit balance is too low",    # Anthropic
    "insufficient_balance",         # DeepSeek / OpenAI-compatible
)

# "Error code: 402 - {...}" is how the OpenAI SDK renders a status into `str(exc)`. Once an
# exception has been re-raised and wrapped, that can be the only place the number survives.
_STATUS_IN_TEXT = re.compile(r"error code:\s*(\d{3})", re.IGNORECASE)
_PAYMENT_REQUIRED = 402

# How many exceptions of a chain to look at. The real one is usually two deep (the group, then
# the SDK's error); the bound is against a cycle, not against depth.
_CREDIT_WALK = 12
_MODEL_WALK = 24

#: The roots of the modules whose exception classes are a PROVIDER'S: the SDKs, and this library.
#: Closed on purpose. A store's own ``NotFoundError`` is not a model outage.
PROVIDER_MODULES = frozenset({"openai", "anthropic", "groq", "google", "mistralai",
                              "cogno_synapse"})

# What a provider's class NAME says when the model is gone, casefolded.
_UNAVAILABLE_NAMES = ("notfound", "not_found", "deprecat")


def _walk(exc: Any, limit: int) -> "list[BaseException]":
    """The exception and everything it wraps: ``ExceptionGroup`` members, ``__cause__`` and
    ``__context__``, breadth-first, each once, at most ``limit`` of them. A chain that cannot be
    followed gives what was read so far: a diagnosis must not raise over the error it reads."""
    out: "list[BaseException]" = []
    seen: "set[int]" = set()
    queue: "list[Any]" = [exc]
    try:
        while queue and len(out) < limit:
            current = queue.pop(0)
            if not isinstance(current, BaseException) or id(current) in seen:
                continue
            seen.add(id(current))
            out.append(current)
            queue.extend(getattr(current, "exceptions", None) or ())
            queue.append(current.__cause__)
            queue.append(current.__context__)
    except Exception:  # noqa: BLE001 — an SDK's own `exceptions` attribute can be anything
        return out
    return out


def _http_status(exc: BaseException) -> "Optional[int]":
    """The HTTP status behind an exception, from an attribute or from the rendered text.

    Stricter and wider than ``_obs.status_of``, which feeds a log line: only an ``int`` counts,
    and the text is read when no attribute carries one."""
    for attr in ("status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    value = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(value, int):
        return value
    found = _STATUS_IN_TEXT.search(str(exc))
    return int(found.group(1)) if found else None


def no_credit_refusal(exc: "Optional[BaseException]") -> str:
    """Did the provider refuse this call for MONEY? Returns the EVIDENCE, or ``""``.

    Two rules, deliberately narrow: **HTTP 402**, which is only ever about money, and a **billing
    marker** in an error's text, on any status. The evidence is that marker or ``"http_402"``,
    never the provider's message.

    ``""`` means *not a credit refusal*, a bare 429 included: that is a rate limit, and a
    different outage. Never raises: an exception that cannot describe itself says nothing, and
    the rest of the chain is still read."""
    for item in _walk(exc, _CREDIT_WALK):
        try:
            text = str(item).lower()
            for marker in _BILLING_MARKERS:
                if marker in text:
                    return marker
            if _http_status(item) == _PAYMENT_REQUIRED:
                return "http_402"
        except Exception:  # noqa: BLE001 — a diagnosis must not replace the exception
            continue
    return ""


def _names_unavailable(cls: type) -> bool:
    name = cls.__name__.casefold()
    return any(marker in name for marker in _UNAVAILABLE_NAMES)


def unavailable_class(exc: Any) -> str:
    """The CLASS name of the provider's «model not found / deprecated» error in ``exc``'s chain,
    or ``""``. Never raises.

    Read off the class, never off the message or the status: its module must belong to a provider
    (:data:`PROVIDER_MODULES`) and its name must say it. A bare 404 is not enough, because a tool
    can 404 for reasons of its own. WHICH model it was is not answered here: the caller knows the
    model it asked for."""
    try:
        for item in _walk(exc, _MODEL_WALK):
            cls = type(item)
            root = (getattr(cls, "__module__", "") or "").split(".", 1)[0]
            if root in PROVIDER_MODULES and _names_unavailable(cls):
                return cls.__name__
    except Exception:  # noqa: BLE001 — a diagnosis must not replace the exception
        return ""
    return ""


__all__ = ["PROVIDER_MODULES", "no_credit_refusal", "unavailable_class"]
