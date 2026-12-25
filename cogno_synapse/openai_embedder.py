"""
cogno_synapse.openai_embedder — OpenAI-compatible embedding provider.

OpenAI's ``/embeddings`` endpoint (text-embedding-3-small / -large / ada-002).
Implements the ``Embedder`` protocol, so any consumer that depends on the
protocol (cogno-anima's stages, the host's memory/persona routing) takes it
without a change.

Like ``OllamaEmbedder`` this is a thin client — caching and token accounting
belong to ``CachingEmbedder``, so they work for every provider::

    embedder = CachingEmbedder(OpenAIEmbedder(model="text-embedding-3-small"))

**The ``dimensions`` parameter is load-bearing, not a tuning knob.** A vector
store's column is fixed width: pgvector ``vector(768)`` rejects a 1536-float row
outright. The v3 models accept a shortened output, so pass the dimension the
store was built for and a cloud embedder drops into a schema sized for a local
one. ada-002 ignores it (fixed 1536) — the caller must size the column to match.

Deliberately NO fallback chain here (the parent's rule, ported verbatim in
spirit): a vector store mixes embedding spaces the moment a failover swaps
providers mid-write, and cosine over two different spaces returns a plausible
number that means nothing. An embedding call must use exactly what was asked
for, or fail loudly.

Optional dependency: ``pip install "cogno-synapse[openai]"`` (or ``openai``).
"""

from __future__ import annotations

import logging
import os

from cogno_synapse._address import refuse_misplaced_password, without_password
from cogno_synapse._math import cosine_similarity
from cogno_synapse._obs import error_label
from cogno_synapse.errors import EmbeddingResponseError, InvalidAPIKeyError

logger = logging.getLogger("cogno_synapse.openai_embedder")


def _is_auth_error(exc: Exception) -> bool:
    if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    return status in (401, 403)


class OpenAIEmbedder:
    """Embedder for OpenAI's ``/embeddings`` API."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        dimensions: int | None = None,
        timeout: int = 120,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.dimensions = dimensions
        self.timeout = timeout
        refuse_misplaced_password(base_url or "")
        self.base_url = base_url
        # One lazily-built AsyncClient reused for the embedder's lifetime. The parent
        # measured 13-16s of repeated TLS handshakes when a client was built per call
        # (worst on skill/persona warm-up, which embeds a burst back-to-back).
        self._client = None
        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set — embedding calls will fail")

    def _get_client(self):  # noqa: ANN202 - the SDK type is optional at import time
        if self._client is None:
            import openai
            kwargs = {"api_key": self.api_key, "timeout": self.timeout}
            if self.base_url:
                kwargs["base_url"], headers = without_password(self.base_url)
                if headers:                     # sent in place of the key, as httpx did from the URL
                    kwargs["default_headers"] = headers
            self._client = openai.AsyncClient(**kwargs)
        return self._client

    async def embed(self, text: str) -> list[float]:
        vec, _ = await self.embed_with_usage(text)
        return vec

    async def embed_with_usage(self, text: str) -> tuple[list[float], int]:
        """Embed ``text`` and report ``(vector, prompt_tokens)``.

        Tokens come from the API's own ``usage.prompt_tokens`` — not a ``len//4``
        heuristic — so the host bills what the provider actually counted.
        """
        if not text:
            return [], 0
        vecs, tokens = await self.embed_batch_with_usage([text])
        return (vecs[0] if vecs else []), tokens

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        vecs, _ = await self.embed_batch_with_usage(texts)
        return vecs

    async def embed_batch_with_usage(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """Embed many texts in ONE request — the re-embedding path (a model switch
        rewrites every stored vector) is otherwise N sequential round trips.

        Empty strings are preserved as empty vectors in their original position
        rather than sent to the API.
        """
        if not texts:
            return [], 0
        wanted = [(i, t) for i, t in enumerate(texts) if t]
        if not wanted:
            return [[] for _ in texts], 0

        params: dict = {"input": [t for _, t in wanted], "model": self.model}
        if self.dimensions:
            params["dimensions"] = self.dimensions
        try:
            resp = await self._get_client().embeddings.create(**params)
        except Exception as exc:  # noqa: BLE001 — classify, then propagate
            if _is_auth_error(exc):
                raise InvalidAPIKeyError(f"OpenAI rejected the API key: {error_label(exc)}") from None
            raise

        # Map by the response's own ``index`` rather than by arrival order. The API documents
        # input order, but pairing a vector with the WRONG text is exactly the silent failure
        # this module exists to avoid — a mis-paired embedding corrupts recall with no error.
        #
        # Fall back to arrival order when an item carries no ``index``. ``base_url`` points this
        # class at any OpenAI-COMPATIBLE provider, and not all of them return the field; with no
        # fallback the whole batch came back as empty vectors, silently — which then reads as
        # cosine 0.0 on every hot-path call (NOUMENO drift, the ID's goal similarity) and, on the
        # re-embedding path, overwrites good stored vectors with nothing.
        out: list[list[float]] = [[] for _ in texts]
        for arrival, item in enumerate(resp.data):
            pos = getattr(item, "index", None)
            if pos is None:
                pos = arrival
            if not isinstance(pos, int) or not 0 <= pos < len(wanted):
                continue
            out[wanted[pos][0]] = list(item.embedding)

        # A short/garbled response must not pass for success: the caller cannot tell an empty
        # vector from a legitimately-empty input string, so say so here instead.
        missing = [i for (i, _) in wanted if not out[i]]
        if missing:
            raise EmbeddingResponseError(
                f"{self.model!r} returned {len(resp.data)} embedding(s) for {len(wanted)} input(s); "
                f"{len(missing)} could not be mapped. Refusing to return empty vectors — writing "
                f"them would corrupt recall with no error.")
        tokens = int(getattr(getattr(resp, "usage", None), "prompt_tokens", 0) or 0)
        return out, tokens

    async def similarity(self, a: str, b: str) -> float:
        sim, _ = await self.similarity_with_usage(a, b)
        return sim

    async def similarity_with_usage(self, a: str, b: str) -> tuple[float, int]:
        # One request for the pair — halves the round trips of the hot path
        # (NOUMENO drift + subject continuity, the ID's goal similarity).
        vecs, tokens = await self.embed_batch_with_usage([a, b])
        return cosine_similarity(vecs[0], vecs[1]), tokens
