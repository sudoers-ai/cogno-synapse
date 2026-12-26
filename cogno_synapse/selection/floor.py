"""A cheap cloud model in front of the floor, on the platform's own key.

A floor is what still answers when nothing else may: often a local model, on a machine with other
work. :func:`platform_cloud_rung` builds one cheap cloud link that the PLATFORM pays for, whoever the
turn belongs to, and :func:`cloud_first` puts it in front of the floor. With no such link the floor is
returned as it is, the same object.

No tenant key is read here, and none can be passed: a floor is the platform's decision, so it is the
platform's bill.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

from cogno_homeo import AttemptRecord

from cogno_synapse.errors import MissingAPIKeyError
from cogno_synapse.fallback import FallbackBackend
from cogno_synapse.ladder import ModelLadder
from cogno_synapse.selection.build import build_chosen
from cogno_synapse.selection.keys import PLATFORM, KeyChoice, cloud_providers

logger = logging.getLogger("cogno_synapse.selection")

#: Called with nothing each time the cheap link was missing, or a link of the chain failed: a counter,
#: usually.
Hook = Callable[[], None]

#: The longest a link in front of another may take. An hour is no clock for a turn, and a number that
#: is not finite is no clock at all.
_LONGEST_S = 3600


def floor_spec(configured: Optional[str], *, ladder: ModelLadder, providers: Sequence[str],
               band: str) -> str:
    """The cheap model, as ``provider:model``: ``configured`` when the operator named one, else the
    first of ``providers`` whose catalog has a model for ``band``. ``""`` when there is none.

    It does not ask whether there is a key: :func:`platform_cloud_rung` does."""
    named = (configured or "").strip()
    if named:
        return named
    for provider in providers:
        model = ladder.route_for(provider, band)
        if model:
            return f"{provider}:{model}"
    return ""


def platform_cloud_rung(spec: str, *, allowed: "Collection[str]", timeout_s: float,
                        efforts: "Optional[Mapping[str, str]]" = None,
                        unavailable: Optional[Hook] = None) -> Optional[Any]:
    """The cheap cloud link of ``spec`` on the platform's key, or ``None``: there is none to add.

    ``allowed`` names the providers the platform agrees to pay for here, compared with the prefix as
    ``spec`` writes it. A local model, an empty ``spec``, any other provider and a missing key all
    give ``None``, call ``unavailable`` and write one line. ``timeout_s`` bounds one call: this link is
    tried first, so it is also what a caller waits before the floor. Every other error is raised."""
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
            or not 0 < timeout_s <= _LONGEST_S:
        raise ValueError(f"timeout_s takes a number of seconds above 0 and up to {_LONGEST_S}")
    if isinstance(allowed, str):
        raise TypeError("allowed takes a collection of provider names")
    prefix = (spec or "").split(":", 1)[0]
    reason = "not_allowed"
    if prefix in allowed and prefix in cloud_providers():
        try:
            return build_chosen(spec, KeyChoice(None, PLATFORM), efforts=efforts, temperature=0.0,
                                timeout=timeout_s)
        except MissingAPIKeyError:
            reason = "no_key"
    logger.warning("event=cloud_rung_unavailable reason=%s spec=%r", reason, spec)
    _tell(unavailable)
    return None


def cloud_first(floor: Any, cloud: Optional[Any], *, unavailable: Optional[Hook] = None) -> Any:
    """``cloud`` and then ``floor``; ``floor`` itself, the same object, when ``cloud`` is ``None``.

    There is no retry in this chain: a second try of the cloud link would be added to the wait in front
    of the floor. ``unavailable`` is called for each attempt that failed, the floor's own included."""
    if cloud is None:
        return floor
    return UniformLadder([cloud, floor], metrics=_FailedRungs(unavailable))


class UniformLadder(FallbackBackend):
    """A chain that promises only what its weakest link can do.

    :class:`~cogno_synapse.fallback.FallbackBackend` offers native tools when ANY link has them, and
    then calls only the links that do: with a local floor behind a cloud link, the floor would be out
    of the chain just when the cloud fails. Here ALL of them must, so a mixed chain takes the text path
    for tools and every link can serve it."""

    def supports_native_tools(self) -> bool:
        return all(bool(getattr(link, "supports_native_tools", lambda: False)())
                   for link in self.backends)


class _FailedRungs:
    """cogno-homeo's sink for :func:`cloud_first`: a failed attempt is counted, a success is not. The
    record's ``error`` is the provider's text, and it is left where it is."""

    def __init__(self, unavailable: Optional[Hook]) -> None:
        self._unavailable = unavailable

    def record(self, attempt: AttemptRecord) -> None:
        if attempt.ok:
            return
        logger.warning("event=floor_rung_failed rung=%s", attempt.provider)
        _tell(self._unavailable)


def _tell(hook: Optional[Hook]) -> None:
    """Call ``hook``; its failure is a line, because it runs inside the call it counts."""
    if hook is None:
        return
    try:
        hook()
    except Exception as exc:  # noqa: BLE001 - a counter does not cost a turn its answer
        logger.warning("event=selection_hook_failed error=%s", type(exc).__name__)


__all__ = ["Hook", "UniformLadder", "cloud_first", "floor_spec", "platform_cloud_rung"]
