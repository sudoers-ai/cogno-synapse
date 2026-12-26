"""The one embedder of a deployment.

A model of a stage can change from one tenant to the next; an embedder cannot. A vector store holds
one embedding space, at one width: a second embedder either fails to insert, or inserts and makes
every similarity a number that means nothing. So there is no tenant here and no tenant's key: a cloud
embedder is paid with the installation's, and ``create_embedder`` refuses to build one without it.

Nothing here reads the environment: the caller passes what its operator configured.

**Changing the model asks for every stored vector to be computed again.** :func:`verify_dimension`
sees the half of that mistake a machine can see, the width, before the first row is written. Another
model of the same width goes through it.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from cogno_synapse._obs import error_label
from cogno_synapse.base import Embedder
from cogno_synapse.cache import CachingEmbedder
from cogno_synapse.errors import SynapseError
from cogno_synapse.factory import create_embedder

logger = logging.getLogger("cogno_synapse.selection")

#: What the check embeds. Only the length of the answer is read.
_PROBE = "embedding dimension probe"


class EmbeddingWidthError(SynapseError):
    """The embedder answers with ``got`` dimensions, and the store was built for ``expected``."""

    def __init__(self, spec: str, *, got: int, expected: int) -> None:
        self.got, self.expected = got, expected
        super().__init__(
            f"The embedder {spec!r} answers with {got} dimensions and the store expects {expected}. "
            f"Point it at a model of {expected} dimensions, or rebuild the store for {got} and embed "
            f"every stored vector again: two embedding spaces in one column spoil the recall without "
            f"an error.")


class EmbedderUnverifiedError(SynapseError):
    """The embedder gave no vector to measure, so nobody knows whether it fits the store."""


def embed_spec(configured: Optional[str], *, default: str) -> str:
    """The ``provider:model`` in force: ``configured`` without outer spaces, or ``default`` when it is
    empty. Read it here for a price or a label too: two readings of one setting drift apart."""
    return (configured or "").strip() or default


def embed_dimensions(configured: Optional[str], *, default: int, unchecked: bool = False) -> int:
    """The width the store was built for: ``configured``, or ``default`` when it is empty.

    Anything but a whole number above zero, of at most six decimal digits, raises ``ValueError``.
    ``unchecked`` — **unsafe**, armed by a literal ``True``: a text that is no number is a line in the
    log and ``default``, and any other whole number is taken, zero and a negative one included. A
    mistyped width then goes on as another store's."""
    text = (configured or "").strip()
    if not text:
        return default
    if unchecked is True:
        try:
            return int(text)
        except ValueError:
            logger.warning("event=embed_width_unreadable using=%d", default)
            return default
    if not (text.isascii() and text.isdigit() and len(text) <= 6 and int(text) > 0):
        raise ValueError("the configured embedding width is not a whole number above zero")
    return int(text)


def build_embedder(spec: str, *, dimensions: int, base_url: str = "", cache: bool = True) -> Embedder:
    """The embedder of ``spec``, asked for vectors of ``dimensions``, inside a
    :class:`~cogno_synapse.cache.CachingEmbedder`.

    ``cache=False`` gives the same model without it, for a job that embeds whole documents: a cached
    text reports zero tokens, so a second pass over a document would look free, and it would push the
    turns' texts out. ``base_url`` is the address of a local model; empty, it is the factory's default.

    Raises what ``create_embedder`` raises. There is no other embedder to fall to: a wrong one writes a
    store that has to be thrown away."""
    address: "dict[str, Any]" = {"base_url": base_url} if base_url else {}
    embedder = create_embedder(spec, dimensions=dimensions, **address)
    logger.info("event=embedder_selected spec=%s dimensions=%d cache=%s", spec, dimensions, bool(cache))
    return CachingEmbedder(embedder) if cache else embedder


async def verify_dimension(embedder: Embedder, *, expected: int, spec: str = "",
                           allow_unverified: bool = False) -> int:
    """Embed one text and return its width, which is ``expected``. For the start of a process.

    :class:`EmbeddingWidthError` when it is another. :class:`EmbedderUnverifiedError` when there is no
    vector to measure: the embedder failed, or answered with an empty one. ``spec`` only names the
    embedder in the error.

    ``allow_unverified`` — **unsafe**, armed by a literal ``True``: "no vector to measure" is a line in
    the log and ``0``. A process then starts while its embedder is down, and with it the mistake this
    check is for."""
    label = "empty_vector"
    try:
        vector = await embedder.embed(_PROBE)
        got = len(vector) if vector is not None else 0
    except Exception as exc:  # noqa: BLE001 - whatever it was, there is no vector
        got, label = 0, error_label(exc)
    if not got:
        if allow_unverified is not True:
            raise EmbedderUnverifiedError(f"The embedder {spec!r} gave no vector to measure ({label}).")
        logger.warning("event=embed_dimension_unverified error=%s", label)
        return 0
    if got != expected:
        raise EmbeddingWidthError(spec, got=got, expected=expected)
    logger.info("event=embed_dimension_ok dimensions=%d", got)
    return got


__all__ = ["EmbedderUnverifiedError", "EmbeddingWidthError", "build_embedder", "embed_dimensions",
           "embed_spec", "verify_dimension"]
