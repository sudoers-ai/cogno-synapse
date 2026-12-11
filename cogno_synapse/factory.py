"""
cogno_synapse.factory — resolve a "provider:model" string to a backend.

A slim, infra-agnostic factory: parse the provider prefix, validate the API key
for cloud providers, instantiate the right backend. A bare string (or "ollama:")
→ Ollama.

Deliberately NOT ported from the parent: the business `_FALLBACK_MATRIX` (model
ladders) and the tenant-key contextvar — those are host concerns. A host that
wants a failover chain composes ``FallbackBackend`` itself.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import MappingProxyType

from cogno_synapse.errors import MissingAPIKeyError
from cogno_synapse.base import Embedder, LLMBackend

__all__ = [
    "create_backend",
    "create_embedder",
    "parse_model_string",
    "openai_compatible_providers",
    "provider_base_url",
    "provider_key_env",
]

_EXTERNAL = {"openai", "anthropic", "groq", "gemini", "bedrock"}
_KEY_ENV = {
    "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "bedrock": "AWS_ACCESS_KEY_ID",
}

# OpenAI-compatible providers: identical Chat Completions API (+ native tools),
# only base_url and the key env var differ — so they all reuse OpenAIBackend
# instead of a class each. NOTE: deliberately NO "mistral" prefix — it would
# clobber Ollama's `mistral:latest` (the default local model in tests/benches).
_OPENAI_COMPATIBLE = {
    "deepseek":   ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "moonshot":   ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
    "kimi":       ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
    "grok":       ("https://api.x.ai/v1", "XAI_API_KEY"),
    "xai":        ("https://api.x.ai/v1", "XAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together":   ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "fireworks":  ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
}


def openai_compatible_providers() -> Mapping[str, tuple[str, str]]:
    """The OpenAI-compatible provider table — ``name → (base_url, key_env)``.

    Public, read-only view over the factory's private ``_OPENAI_COMPATIBLE``: a host can
    read the table (to derive a key name, list the providers it supports, etc.) but can never
    mutate the library's copy. Returned as a ``MappingProxyType`` over a fresh ``dict``, so
    neither the proxy nor any dict reachable through it is the lib's own table; the values are
    tuples, already immutable. The contents are exactly what ``_OPENAI_COMPATIBLE`` holds — this
    exposes, it does not change, the factory's routing.
    """
    return MappingProxyType(dict(_OPENAI_COMPATIBLE))


def provider_base_url(name: str) -> str:
    """The base URL for an OpenAI-compatible ``name`` (e.g. "deepseek"). ``KeyError`` if unknown."""
    return _OPENAI_COMPATIBLE[name][0]


def provider_key_env(name: str) -> str:
    """The API-key env-var name for an OpenAI-compatible ``name``. ``KeyError`` if unknown."""
    return _OPENAI_COMPATIBLE[name][1]


def _key_env(provider: str) -> str:
    if provider in _KEY_ENV:
        return _KEY_ENV[provider]
    if provider in _OPENAI_COMPATIBLE:
        return _OPENAI_COMPATIBLE[provider][1]
    return ""


def parse_model_string(model_string: str) -> tuple[str, str]:
    """"provider:model" → (provider, model). Bare/unknown prefix → ("ollama", ...)."""
    if not model_string:
        return "ollama", "llama3.2"
    if ":" in model_string:
        prefix, rest = model_string.split(":", 1)
        prefix = prefix.lower()
        if prefix in _EXTERNAL or prefix in _OPENAI_COMPATIBLE or prefix == "ollama":
            return prefix, rest
    return "ollama", model_string


def _key_present(provider: str) -> bool:
    val = os.environ.get(_key_env(provider), "")
    return bool(val) and val.lower() != "dummy" and "sk-proj-*" not in val


#: What the factory has always given an Ollama backend: a local model on CPU can take minutes
#: for one generation, so the 30 s cloud timeout does not apply to it.
_OLLAMA_FACTORY_TIMEOUT_S = 600


def create_backend(
    model_string: str,
    *,
    api_key: str | None = None,
    base_url: str = "http://localhost:11434",
    temperature: float | None = None,
    num_ctx: int | None = 8192,
    max_tokens: int = 4096,
    timeout: float | None = None,
) -> LLMBackend:
    """Instantiate a single backend for ``model_string`` (e.g. "openai:gpt-4o-mini").

    ``timeout`` is per CALL. ``None`` → a cloud backend takes ``timeouts.cloud_timeout()`` (30 s,
    ``COGNO_CLOUD_TIMEOUT_S``), and Ollama keeps the 600 s it always got here (a local model on
    CPU can take minutes). Until 0.1.4 every backend got 600 s; ``cogno_synapse.timeouts`` says
    why that changed.

    ``api_key`` overrides the env-var lookup — the host passes a per-tenant key (BYOK);
    when None the provider falls back to its env var. Raises ``MissingAPIKeyError`` if a
    cloud provider is requested with neither (fail loudly, never silently degrade).
    """
    provider, model = parse_model_string(model_string)

    if (provider in _EXTERNAL or provider in _OPENAI_COMPATIBLE) \
            and not api_key and not _key_present(provider):
        raise MissingAPIKeyError(
            f"Model '{model_string}' needs {_key_env(provider)} or an explicit api_key."
        )

    from cogno_synapse.timeouts import cloud_timeout
    cloud = timeout if timeout is not None else cloud_timeout()

    if provider in _OPENAI_COMPATIBLE:
        url, env = _OPENAI_COMPATIBLE[provider]
        from cogno_synapse.openai_backend import OpenAIBackend
        return OpenAIBackend(model=model, api_key=api_key or os.environ.get(env), base_url=url,
                             temperature=temperature, max_tokens=max_tokens, timeout=cloud)

    if provider == "openai":
        from cogno_synapse.openai_backend import OpenAIBackend
        return OpenAIBackend(model=model, api_key=api_key, temperature=temperature,
                             max_tokens=max_tokens, timeout=cloud)
    if provider == "anthropic":
        from cogno_synapse.anthropic_backend import AnthropicBackend
        return AnthropicBackend(model=model, api_key=api_key, temperature=temperature,
                                max_tokens=max_tokens, timeout=cloud)
    if provider == "groq":
        from cogno_synapse.groq_backend import GroqBackend
        return GroqBackend(model=model, api_key=api_key, temperature=temperature,
                           max_tokens=max_tokens, timeout=cloud)
    if provider == "gemini":
        from cogno_synapse.gemini_backend import GeminiBackend
        return GeminiBackend(model=model, api_key=api_key, temperature=temperature,
                             max_tokens=max_tokens, timeout=cloud)
    if provider == "bedrock":
        from cogno_synapse.bedrock_backend import BedrockBackend
        return BedrockBackend(model=model, temperature=temperature, max_tokens=max_tokens, timeout=cloud)

    from cogno_synapse.ollama import OllamaBackend
    return OllamaBackend(model=model, base_url=base_url, temperature=temperature,
                         num_ctx=num_ctx, max_tokens=max_tokens,
                         timeout=timeout if timeout is not None else _OLLAMA_FACTORY_TIMEOUT_S)


def create_embedder(
    model_string: str,
    *,
    api_key: str | None = None,
    base_url: str = "http://localhost:11434",
    dimensions: int | None = None,
    timeout: int = 120,
) -> "Embedder":
    """Instantiate an ``Embedder`` for ``model_string`` (e.g. "openai:text-embedding-3-small").

    Mirrors :func:`create_backend` — same ``provider:model`` grammar, same loud failure on a
    cloud provider with no key — for the OTHER protocol. Bare/unknown prefix → Ollama.

    ``dimensions`` is the vector width the STORE was built for (pgvector columns are fixed
    width). Providers that support a shortened output honour it; Ollama ignores it, since a
    local model's width is a property of the model.

    Deliberately returns ONE embedder, never a fallback chain: failing over mid-write mixes
    embedding spaces in a single column, and cosine across spaces is meaningless while still
    returning a plausible number. Fail loudly instead — see ``openai_embedder`` for the note.
    """
    provider, model = parse_model_string(model_string)

    if (provider in _EXTERNAL or provider in _OPENAI_COMPATIBLE) \
            and not api_key and not _key_present(provider):
        raise MissingAPIKeyError(
            f"Embedding model '{model_string}' needs {_key_env(provider)} or an explicit api_key."
        )

    if provider == "openai":
        from cogno_synapse.openai_embedder import OpenAIEmbedder
        return OpenAIEmbedder(model=model, api_key=api_key, dimensions=dimensions,
                              timeout=timeout)

    if provider == "gemini":
        from cogno_synapse.gemini_embedder import GeminiEmbedder
        return GeminiEmbedder(model=model, api_key=api_key, dimensions=dimensions,
                              timeout=timeout)

    if provider == "bedrock":
        from cogno_synapse.bedrock_embedder import BedrockEmbedder
        return BedrockEmbedder(model=model, dimensions=dimensions, timeout=timeout)

    if provider in _EXTERNAL or provider in _OPENAI_COMPATIBLE:
        # Everything else is refused AT CONSTRUCTION rather than routed hopefully. anthropic and
        # groq publish no embedding endpoint at all. The OpenAI-COMPATIBLE prefixes are the
        # subtler case: sharing /chat/completions says nothing about /embeddings, and several
        # (deepseek, xai, openrouter) do not serve it — routing them here would build fine and
        # 404 on the first turn instead. A wrong-provider embedder is a corrupt vector store,
        # not a degraded feature, so the failure belongs here where it is obvious.
        raise NotImplementedError(
            f"No embedding backend for provider '{provider}'. "
            f"Supported: ollama, openai, gemini, bedrock."
        )

    from cogno_synapse.ollama import OllamaEmbedder
    return OllamaEmbedder(model=model, base_url=base_url, timeout=timeout)
