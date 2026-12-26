"""Whose key a backend spends, written on the backend where it is built and read back per model.

A ledger prices a call by its model. Whether the tenant or the platform was charged for it is another
fact, known for one instant: when the key is chosen. :func:`stamp_origin` keeps it on the backend, as
the attribute ``key_origin``, and :func:`origins_of` with :func:`origin_for` answer it for the model
that a call says it ran on. ``None`` is "not measured", and it is what every doubt reads as.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, TypeVar

B = TypeVar("B")


def stamp_origin(backend: B, origin: Optional[str]) -> B:
    """Write ``origin`` on ``backend`` and return the same object. ``None`` is written too, so an
    object used again never keeps an old value.

    A backend that takes no attribute stays without one, which reads as "not measured": a record that
    cannot be made does not stop the call."""
    stamped: Any = backend
    try:
        stamped.key_origin = origin
    except (AttributeError, TypeError):
        pass
    return backend


def leaf_origins(backend: Any) -> "list[tuple[str, Optional[str]]]":
    """``(model, origin)`` of every backend at the end of ``backend``, in order.

    A chain is opened through its public ``backends``, a chain inside a chain too; one that holds
    itself is opened once. A backend with no ``model`` is left out."""
    return _leaves(backend, ())


def _leaves(backend: Any, above: "tuple[int, ...]") -> "list[tuple[str, Optional[str]]]":
    links = getattr(backend, "backends", None)
    if links:
        if id(backend) in above:
            return []
        return [leaf for link in links for leaf in _leaves(link, (*above, id(backend)))]
    model = getattr(backend, "model", None)
    return [(str(model), getattr(backend, "key_origin", None))] if model else []


def origins_of(backends: "Iterable[Any]") -> "dict[str, list[Optional[str]]]":
    """``{model: [each origin it has, once]}`` over the backends of one attempt; a ``None`` among them
    has no model and adds nothing. A model that two links spend with different keys keeps both."""
    found: "dict[str, list[Optional[str]]]" = {}
    for backend in backends:
        for model, origin in leaf_origins(backend):
            seen = found.setdefault(model, [])
            if origin not in seen:
                seen.append(origin)
    return found


def origin_for(model: Optional[str],
               origins: "Mapping[str, list[Optional[str]]]") -> Optional[str]:
    """The one origin of ``model``, or ``None``: it is not there, it was not measured, or it has two
    (the name alone does not say which link answered)."""
    seen = origins.get(model) if model is not None else None
    return seen[0] if seen and len(seen) == 1 else None


__all__ = ["leaf_origins", "origin_for", "origins_of", "stamp_origin"]
