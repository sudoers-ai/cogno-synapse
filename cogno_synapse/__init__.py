"""
cogno-synapse — the model-transport layer of the Cogno stack.

Named for the *synapse*: the junction that carries the signal between neurons.
Where cogno-anima is the mind and cogno-engram is the memory, cogno-synapse is
the channel the mind speaks to language/embedding models through — a set of
structurally-typed backend protocols plus concrete implementations (Ollama +
cloud providers), a single-backend factory, a resilient fallback chain, and the
text-fallback tool-call parser.

The protocols are the light, stable contract everyone shares; the concrete cloud
backends are optional extras (lazy-imported SDKs). Resilience (breaker/retry/
metrics) is delegated to cogno-homeo.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("cogno-synapse")
except PackageNotFoundError:  # source tree without an installed dist (e.g. vendored checkout)
    __version__ = "0.0.0"


from cogno_synapse.base import (
    LLMBackend, ToolCallingBackend, StructuredBackend, Embedder, cached_tokens_of,
    schema_applied_of, schema_dialect_of, served_model_of, system_fingerprint_of,
)
from cogno_synapse.schema import (
    BACKEND_SCHEMA_SUPPORT, CHAIN_DIALECT, SCHEMA_ANNOUNCEMENTS, SCHEMA_DIALECTS, SCHEMA_FORMS,
    SCHEMA_RECEIPTS, SCHEMA_REFUSED, schema_digest, to_dialect,
)
from cogno_synapse.ollama import OllamaBackend, OllamaEmbedder
from cogno_synapse.cache import CachingEmbedder, EmbeddingUsage
from cogno_synapse.tool_parsing import parse_tool_calls_from_text
from cogno_synapse.openai_backend import OpenAIBackend
from cogno_synapse.openai_embedder import OpenAIEmbedder
from cogno_synapse.gemini_embedder import GeminiEmbedder
from cogno_synapse.bedrock_embedder import BedrockEmbedder
from cogno_synapse.anthropic_backend import AnthropicBackend
from cogno_synapse.groq_backend import GroqBackend
from cogno_synapse.gemini_backend import GeminiBackend
from cogno_synapse.bedrock_backend import BedrockBackend
from cogno_synapse.fallback import FallbackBackend
from cogno_synapse.factory import (
    create_backend, create_embedder, parse_model_string,
    openai_compatible_providers, provider_base_url, provider_key_env,
)
from cogno_synapse.ladder import ModelLadder
from cogno_synapse.key_probe import API_KEY_PROBES, probe_api_key
from cogno_synapse.api_keys import (
    ApiKeyRecord, ApiKeyStore, ApiKeyValidator, InMemoryApiKeyStore, key_validator, mask_key,
)
from cogno_synapse.model_listing import Listing, LiveModels, fetch_models
from cogno_synapse.outages import (
    CREDIT_DEGRADED_SECONDS, CREDIT_OK, NO_CREDITS, CreditLatch, no_credit_refusal,
    unavailable_class,
)
from cogno_synapse.errors import SynapseError, MissingAPIKeyError, InvalidAPIKeyError, EmbeddingResponseError

__all__ = [
    "LLMBackend",
    "ToolCallingBackend",
    "StructuredBackend",
    "Embedder",
    "cached_tokens_of",
    "schema_dialect_of",
    "schema_applied_of",
    "SCHEMA_FORMS",
    "SCHEMA_DIALECTS",
    "SCHEMA_ANNOUNCEMENTS",
    "SCHEMA_RECEIPTS",
    "SCHEMA_REFUSED",
    "CHAIN_DIALECT",
    "BACKEND_SCHEMA_SUPPORT",
    "to_dialect",
    "schema_digest",
    "system_fingerprint_of",
    "served_model_of",
    "OllamaBackend",
    "OllamaEmbedder",
    "CachingEmbedder",
    "EmbeddingUsage",
    "parse_tool_calls_from_text",
    "OpenAIBackend",
    "OpenAIEmbedder",
    "GeminiEmbedder",
    "BedrockEmbedder",
    "AnthropicBackend",
    "GroqBackend",
    "GeminiBackend",
    "BedrockBackend",
    "FallbackBackend",
    "create_backend",
    "create_embedder",
    "parse_model_string",
    "openai_compatible_providers",
    "provider_base_url",
    "provider_key_env",
    "ModelLadder",
    "API_KEY_PROBES",
    "probe_api_key",
    "ApiKeyRecord",
    "ApiKeyStore",
    "ApiKeyValidator",
    "InMemoryApiKeyStore",
    "key_validator",
    "mask_key",
    "fetch_models",
    "LiveModels",
    "Listing",
    "no_credit_refusal",
    "CreditLatch",
    "CREDIT_OK",
    "NO_CREDITS",
    "CREDIT_DEGRADED_SECONDS",
    "unavailable_class",
    "SynapseError",
    "MissingAPIKeyError",
    "InvalidAPIKeyError",
    "EmbeddingResponseError",
]
