"""One model per stage of a pipeline, from the settings a tenant saved.

A console saves a flat map, ``{"writer_model": "openai:small", "general_model": …}``. A
:class:`StageKnobs` says which of those settings decide a stage, finest first, and
:class:`ModelRouter` turns the map into backends: each with the key
:func:`~cogno_synapse.selection.keys.choose_key` picked, a retry, and one client per tenant and model
instead of one per turn. The stages, the names of the settings and their order are the caller's: this
module knows none.

:class:`Climb` is the other half: one stage that moves to a stronger model on a hard turn.
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from cogno_homeo import RetryPolicy

from cogno_synapse.fallback import FallbackBackend
from cogno_synapse.ladder import ModelLadder
from cogno_synapse.selection.build import build_chosen
from cogno_synapse.selection.keys import KeyChoice, KeyRules, SecretReader, choose_key

logger = logging.getLogger("cogno_synapse.selection")

#: What a setting holds when it holds no choice. A list or a mapping is no setting: ``TypeError``.
_INHERIT = frozenset((None, "", "__inherit__", "inherit", "default"))

#: ``(ctx, stage) -> the stronger backend, or None``: asked in the middle of a turn, so it only looks up.
Escalator = Callable[[Any, str], Any]


def _names(value: "tuple[str, ...]", what: str) -> "tuple[str, ...]":
    names = tuple(value)
    if isinstance(value, str) or not all(isinstance(name, str) for name in names):
        raise TypeError(f"{what} takes a tuple of names")
    return names


@dataclass(frozen=True)
class StageKnobs:
    """The settings that decide one stage: ``models`` and ``temperatures``, each finest first, and
    whether the stage expects JSON (``json``), which a local model has to be told."""

    models: "tuple[str, ...]"
    temperatures: "tuple[str, ...]" = ()
    json: bool = False

    def __post_init__(self) -> None:
        for name in ("models", "temperatures"):
            object.__setattr__(self, name, _names(getattr(self, name), name))


@dataclass(frozen=True)
class Climb:
    """Which stage may move to a stronger model, and how far.

    ``bands`` are the complexities of a turn, weakest first. ``ceiling`` is the highest band that is
    served without anybody asking: it does not climb, and neither does any band under it. A turn above
    it climbs when its own ceiling allows: ``ctx.metadata[metadata_key]`` (this turn's), else the first
    of ``knobs`` that the tenant's routing sets, else ``ceiling``. A ceiling that is no band reads as
    ``ceiling``. The turn's own wins over the tenant's in both directions."""

    stage: str
    bands: "tuple[str, ...]"
    ceiling: str
    knobs: "tuple[str, ...]" = ()
    metadata_key: str = ""

    def __post_init__(self) -> None:
        for name in ("bands", "knobs"):
            object.__setattr__(self, name, _names(getattr(self, name), name))
        if self.ceiling not in self.bands or any(band != band.upper() for band in self.bands):
            raise ValueError("bands takes upper-case names, and ceiling is one of them")


def _setting(routing: "Mapping[str, Any]", knobs: "tuple[str, ...]") -> Optional[str]:
    """The first of ``knobs`` that says something, as text."""
    return next((str(value) for value in map(routing.get, knobs) if value and value not in _INHERIT),
                None)


def resolve_specs(routing: "Optional[Mapping[str, Any]]",
                  stages: "Mapping[str, StageKnobs]") -> "dict[str, str]":
    """``{stage: spec}`` for the stages ``routing`` chooses a model for; the others are absent, which
    is how a caller knows to keep its own default."""
    found = {stage: _setting(routing or {}, knobs.models) for stage, knobs in stages.items()}
    return {stage: spec for stage, spec in found.items() if spec}


def _temperature(routing: "Mapping[str, Any]", knobs: "tuple[str, ...]") -> Optional[float]:
    value: Any
    for value in map(routing.get, knobs):
        if value in _INHERIT:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isnan(number):
            return min(max(number, 0.0), 2.0)
    return None


def resolve_temperatures(routing: "Optional[Mapping[str, Any]]",
                         stages: "Mapping[str, StageKnobs]") -> "dict[str, float]":
    """``{stage: temperature}``, from the first setting of each stage that is a number, held between 0
    and 2. A setting that is not a number is passed over, and the next one is read; a list or a mapping
    is no setting at all, and raises ``TypeError``."""
    found = {stage: _temperature(routing or {}, knobs.temperatures) for stage, knobs in stages.items()}
    return {stage: number for stage, number in found.items() if number is not None}


class ModelRouter:
    """A tenant's routing map → the backends of a turn.

    ``secrets`` and ``rules`` say who pays, as in :func:`~cogno_synapse.selection.keys.choose_key`, and
    ``rules`` has no default. ``retry`` is the policy of each call (``None``: one attempt), ``efforts``
    and ``base_url`` are those of :func:`~cogno_synapse.selection.build.build_chosen`, and ``climb`` is
    what :meth:`escalator_for` needs.

    A client is built once per (tenant, model, JSON, temperature), and the ``cache_size`` used last are
    kept. One that leaves the cache is not closed: a turn may be in the middle of a call with it. The
    KEY is read again on every turn, and a client built with another one is built again: a tenant that
    replaces its key stops spending the old one, and a tenant that adds its first stops spending the
    platform's.

    ``keep_first_key`` — **unsafe**, armed by a literal ``True``: the key is read when the client is
    built and never again. It saves the read, and a key that was replaced or removed is spent until the
    process ends; so is the platform's, for a tenant that has added its own since. When first turns
    arrive together and read two keys, the one that is kept is the one whose answer came last."""

    def __init__(self, secrets: Optional[SecretReader], *, stages: "Mapping[str, StageKnobs]",
                 rules: KeyRules, climb: Optional[Climb] = None, retry: Optional[RetryPolicy] = None,
                 efforts: "Optional[Mapping[str, str]]" = None, base_url: str = "",
                 cache_size: int = 512, keep_first_key: bool = False) -> None:
        if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 1:
            raise ValueError("cache_size takes a whole number of clients, 1 or more")
        self._secrets = secrets
        self._stages = dict(stages)
        self._rules = rules
        self._climb = climb
        self._retry = retry
        self._efforts = efforts
        self._base_url = base_url
        self._cache_size = cache_size
        self._keep_first_key = keep_first_key
        self._built: "OrderedDict[tuple[str, str, bool, float], tuple[KeyChoice, Any]]" = OrderedDict()

    async def backends_for(self, tenant_id: str,
                           routing: "Optional[Mapping[str, Any]]") -> "dict[str, Any]":
        """``{"<stage>_backend": backend}`` for the stages the map chooses, ``{}`` when it chooses none.
        Two stages with the same model, format and temperature share one.

        Raises what :func:`~cogno_synapse.selection.keys.choose_key` and the factory raise, for any one
        stage: whether the turn goes on with another model, and who pays for that, is the caller's."""
        temperatures = resolve_temperatures(routing, self._stages)
        chosen: "dict[str, KeyChoice]" = {}
        return {f"{stage}_backend": await self._backend(
                    tenant_id, spec, json=self._stages[stage].json,
                    temperature=temperatures.get(stage, 0.0), chosen=chosen)
                for stage, spec in resolve_specs(routing, self._stages).items()}

    async def escalator_for(self, tenant_id: str, routing: "Optional[Mapping[str, Any]]", *,
                            allow: bool, ladder: ModelLadder,
                            on_escalated: "Optional[Callable[[Any, str], None]]" = None,
                            ) -> Optional[Escalator]:
        """What moves the climbing stage to a stronger model on a hard turn, or ``None``: nothing can.

        The model the tenant chose is the floor and names the provider; the target of each band above
        :attr:`Climb.ceiling` comes from ``ladder``, and only one higher on it than the floor counts.
        Every target is built here, with the same key rule as the floor, so the escalator only looks
        up. Cloud models only. ``allow`` is the caller's permission, a literal ``True`` and nothing else.

        The escalator reads ``ctx.id_result.complexity`` and ``ctx.metadata``. ``on_escalated`` is told
        ``(ctx, stage)`` right before a stronger backend is handed over; when it fails the stage stays
        on its floor, because a dearer model nobody recorded is one nobody can explain."""
        climb = self._climb
        if allow is not True or climb is None:
            return None
        settings = routing or {}
        spec = resolve_specs(settings, self._stages).get(climb.stage)
        if not spec or ":" not in spec:
            return None
        provider, floor = spec.split(":", 1)
        rungs = ladder.tiers(provider)
        if provider == "ollama" or floor not in rungs:
            return None
        temperature = resolve_temperatures(settings, self._stages).get(climb.stage, 0.0)
        tenants = str(_setting(settings, climb.knobs) or climb.ceiling)
        chosen: "dict[str, KeyChoice]" = {}
        stronger: "dict[str, Any]" = {}
        for band in climb.bands[climb.bands.index(climb.ceiling) + 1:]:
            target = ladder.route_for(provider, band)
            if target and target in rungs and rungs.index(target) > rungs.index(floor):
                stronger[band] = await self._backend(tenant_id, f"{provider}:{target}", json=False,
                                                     temperature=temperature, chosen=chosen)
        if not stronger:
            return None

        def escalate(ctx: Any, stage: str) -> Any:
            if stage != climb.stage:
                return None
            band = (getattr(getattr(ctx, "id_result", None), "complexity", "") or "").upper()
            if band not in stronger:
                return None
            metadata = getattr(ctx, "metadata", None) or {}
            ceiling = str(metadata.get(climb.metadata_key) or tenants).upper()
            if ceiling not in climb.bands:
                ceiling = climb.ceiling
            if climb.bands.index(band) > climb.bands.index(ceiling):
                return None
            if on_escalated is not None:
                try:
                    on_escalated(ctx, stage)
                except Exception as exc:  # noqa: BLE001 - see above: no record, no climb
                    logger.warning("event=selection_hook_failed error=%s", type(exc).__name__)
                    return None
            return stronger[band]

        return escalate

    async def _backend(self, tenant_id: str, spec: str, *, json: bool, temperature: float,
                       chosen: "dict[str, KeyChoice]") -> Any:
        """The client for this tenant and model, built when there is none with the key in force.
        ``chosen`` holds the keys this turn has read: the stages of one model pay one way."""
        at = (tenant_id, spec, json, temperature)
        held = self._built.get(at) if self._keep_first_key is True else None
        if held is None:
            if spec not in chosen:
                chosen[spec] = await choose_key(spec, secrets=self._secrets, tenant_id=tenant_id,
                                                rules=self._rules)
            choice = chosen[spec]
            held = self._built.get(at)          # after the await: another turn may have been here
            if held is None or held[0] != choice:
                backend = build_chosen(spec, choice, efforts=self._efforts, base_url=self._base_url,
                                       any_answer_is_a_key=self._rules.any_answer_is_a_key,
                                       temperature=temperature)
                if json and hasattr(backend, "format"):     # a local model; a cloud one obeys the prompt
                    backend.format = "json"
                held = (choice, FallbackBackend([backend], policy=self._retry))
                self._built[at] = held
        self._built.move_to_end(at)
        while len(self._built) > self._cache_size:
            self._built.popitem(last=False)
        return held[1]


__all__ = ["Climb", "Escalator", "ModelRouter", "StageKnobs", "resolve_specs", "resolve_temperatures"]
