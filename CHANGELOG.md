# Changelog

## Unreleased — outages, the model listing, a tenant's keys, the ladder and whose key pays

- **`cogno_synapse.outages`**: `no_credit_refusal` says when a provider refused a call for money
  and `unavailable_class` names a provider's "this model is gone", both by walking the exception
  chain against a fixed vocabulary. An exception whose text cannot be read yields `""`.
  `CreditLatch` holds the last refusal for money for a window (900 s by default), for the status
  page that is read between two calls: `ok` or `no_credits`, and the marker behind it.
- **`cogno_synapse.model_listing`**: `LiveModels` asks a provider which models it still serves,
  caches the answer and fails open. A 200 that carries no usable model id is `UNAVAILABLE`, is
  logged with a fixed-vocabulary line and is never cached.
- **`cogno_synapse.api_keys`**: the store of the keys a deployment's tenants bring. `ApiKeyStore` is
  the port, `ApiKeyRecord` what may be shown of a key, `InMemoryApiKeyStore` the reference for
  development and tests, `mask_key` the display hint (nothing of a key shorter than 20 characters).
  `key_validator` is one
  `(provider, api_key) -> bool` over `probe_api_key` and the probes a caller has of its own.
- **`cogno_synapse.ladder`**: `ModelLadder(catalog)` reads the catalog a caller passes: the model of a
  complexity band, the rung above a model, and a provider's rungs in order. No catalog ships with it.
- **Fixed: `event=byok_probe_error` could write the key.** It printed the exception's text, and the
  HTTP client's error for an illegal header value (a key pasted with a line break in it) quotes the
  whole header. The line now carries the exception's class name.
- **Fixed: the Gemini probe put the key in the URL**, which `httpx` writes at INFO. It goes in the
  `x-goog-api-key` header, as `GeminiEmbedder` already sends it.
- **`probe_api_key` refuses a key its provider's header cannot carry** (a control character, a space
  at either end of the header's value): `False`, before there is a request. It used to read as valid
  because the request failed, and `httpcore` wrote the refused header at DEBUG.
- **Fixed: a second system message took the place of the first** in `chat_with_tools` of
  `AnthropicBackend`, `BedrockBackend` and `GeminiBackend`. When a list opened with who the assistant is
  and had a note after the user's message, the model received the note alone. It now receives every
  system message, in order, with a blank line between two. One system message makes the request it made.
- **`BedrockBackend` and `GeminiBackend` take a system message in parts** (a list of text parts) and send
  the text of the parts. They sent the list itself, which the SDK of Bedrock refuses, and the one of Gemini
  when a part names its `type`.
- **`cogno_synapse.selection`**: which model a call runs on, and whose key it leaves with. Every name,
  list and number of a deployment is a parameter.
  - `choose_key` answers who pays before there is a backend: the key the tenant stored, or a refusal.
    The platform's key is spent only where a field of `KeyRules` says so by name. With
    `platform_pays_without_key`, that is after the store answered "there is none" for every name of the
    provider. A store that fails, or that holds something that is not a key, refuses the call
    (`KeyStoreUnavailableError`). The fields that loosen this are marked **unsafe** and are off by
    default. A name in `KeyRules` that is no cloud provider's is a `ValueError`. `ApiKeySecrets` reads
    the keys from an `ApiKeyStore`.
  - `build_backend` builds one spec or a chain with the key chosen for each link, and writes whose it is
    on the backend (`stamp_origin`); `origins_of` and `origin_for` read it back per model, for a ledger.
    `build_chosen` builds one spec from a choice already made, and refuses one that names the tenant as
    the payer and has no key of its own.
  - `ModelRouter` turns a tenant's settings into one backend per stage. The key is read on every turn: a
    tenant that replaces its key stops spending the old one. `escalator_for` moves one stage to a
    stronger model on a hard turn, up to a ceiling.
  - `platform_cloud_rung` and `cloud_first` put a cheap cloud model, on the platform's key and with a
    clock, in front of a floor. `UniformLadder` promises native tools only when every link has them.
  - `build_embedder` and `verify_dimension`: the one embedder of a deployment, and the check of its width
    before the first row is written.
- **A test compares `LOGGING.md` with the source**: the events, their levels and the loggers.

### Security

- **A provider's exception is named by its class and its status, never by its text.** The provider
  writes that text, and it can quote the key it refused.
  - `event=generate_retryable` logs `error=<class name>` beside the `status=` it already had, and
    `event=schema_unconvertible` logs `reason=<class name>`.
  - `InvalidAPIKeyError`, from the five cloud backends and `OpenAIEmbedder`, reads
    `…: AuthenticationError status=401` (Bedrock: `… code=AccessDeniedException`). It is raised
    `from None`, so its traceback does not print the provider's exception; code still finds that
    exception at `__context__`, and `no_credit_refusal` and `unavailable_class` read it there.
  - A test reads every log call and every `raise` of the package from its source. It follows an
    exception into a helper that logs its argument, knows a logger by its other names, and refuses a
    `raise` in a handler that is not `from None`.
- **A password in the `base_url` of an Ollama backend or embedder is written nowhere.**
  `event=embed_endpoint_missing` logs the scheme, host and port of `base_url`. `user:password@` leaves
  the URL and is sent as basic authentication, the header the HTTP client already made of it: that
  client writes the URL of each request at INFO and quotes it in `httpx.HTTPStatusError`. A `base_url`
  that does not read as a URL is still an `httpx.InvalidURL`, whose text no longer quotes it.
- **The same holds for `OpenAIBackend` and `OpenAIEmbedder`.** A user and a password in their `base_url`
  are sent through the SDK's default headers, as the same `Authorization: Basic …` as before, and leave
  the URL: `httpx` wrote it at INFO, the SDK at DEBUG, and both quoted it in the errors behind a refusal.
- **A `base_url` with an `@` that does not end a user and a password is refused at construction**, by
  those four classes, with an `httpx.InvalidURL` that does not quote it. A password with an unescaped
  `/`, `?` or `#` ended the host there: the rest of it was the path of every request, in the log and in
  the errors. Percent-encode it (`/` is `%2F`). An `@` in the path or in the query of an address is
  refused too: write it `%40`.
- **A `base_url` with a user or a password and no host is refused at construction too**, with an
  `httpx.InvalidURL` that does not quote it. `http://user:password@//v1` lost its `user:password@` and
  became `http://v1`: the password was sent to a host named `v1`.

## 0.1.6 — 2026-12-10 — a public accessor over the OpenAI-compatible provider table

- **New public API on `cogno_synapse.factory`** (also re-exported from the package root), exposing
  the provider routing table that was private until now:
  - `openai_compatible_providers() -> Mapping[str, tuple[str, str]]` — the full
    `name → (base_url, key_env)` table as a read-only `MappingProxyType` over a **fresh copy**, so
    a consumer can read or enumerate the providers but can never mutate the library's own table.
  - `provider_base_url(name) -> str` and `provider_key_env(name) -> str` — the two fields for a
    single provider (`KeyError` if the name is unknown).
- **No behaviour change.** The accessor only exposes what `_OPENAI_COMPATIBLE` already held; the
  factory's routing, timeouts and key validation are untouched.
- **Tests:** `tests/unit/test_provider_accessor.py` — the accessor returns byte-identical
  `(base_url, key_env)` for all eight entries against a literal control dict, the returned mapping
  is immutable and a copy (mutating it or its source does not reach the lib), and the single-field
  accessors agree with the table.

## 0.1.5 — Ollama and Gemini reuse their HTTP client too

- **The defect:** 0.1.4 reused ONE client per backend instance for OpenAI/Anthropic/Groq, but
  left two backends building a fresh client on every call — the handshake tax it had just
  removed, still paid by the two it did not reach:
  - `OllamaBackend` and `OllamaEmbedder` opened an `async with httpx.AsyncClient(...)` on every
    `/api/generate`, `/api/embed`, `/api/embeddings` and `/api/tags` call;
  - `GeminiBackend` built a fresh `genai.Client(...)` in `generate` and again in
    `chat_with_tools`.
- **Both now reuse one client per instance (and per event loop)** via the same
  `_client_cache.LoopBoundClient` the cloud backends use. The client is built on the first call
  and reused by every call after it; a new event loop gets a new client (an httpx pool is bound
  to its loop). Each gained an `aclose()` a host calls at shutdown.
- **Nothing the provider sees changes:** same endpoints, same payloads, same timeouts. The
  Ollama `is_available` probe keeps its own 3 s by overriding it per request, rather than owning
  a second client.
- **`LoopBoundClient.aclose()` now closes whichever closer the client offers** — `aclose()` for a
  raw `httpx.AsyncClient`, `close()` for the SDK clients — so the one cache serves both without
  leaking the httpx pool. The SDK backends' behaviour is unchanged (they have `close()` only).
- **The pin bump in the consumers (cogno-anima, the host) is a follow-up** — this release only
  touches `cogno-synapse`.
- **Tests:** `tests/unit/test_ollama_gemini_client_reuse.py` (fake client, no network): N calls
  build ONE client; `aclose` closes the cached one and the next call rebuilds; `is_available`
  reuses the client and keeps its 3 s; a new event loop gets a new client; Gemini builds and
  reuses one `genai.Client` (fake SDK module).

## 0.1.4 — a cloud call gives up at 30 s, retries in ONE layer, and reuses its client

- **The defect, measured downstream:** a turn of 1009 s. Every backend got a 600 s timeout from
  the factory. The SDK clients retried twice on their own UNDER the host's retry policy
  (cogno-homeo): a hung provider held a turn for up to 600 s × 3 SDK attempts × 3 homeo attempts.
  And every call built a new SDK client, so every call paid a new TCP + TLS handshake.
- **The per-call timeout of a cloud backend is 30 s** (`timeouts.DEFAULT_CLOUD_TIMEOUT_S`).
  - The factory gives it to every cloud backend. `OpenAIBackend` (and the OpenAI-compatible
    providers), `AnthropicBackend` and `GroqBackend` default to it when built directly too;
    `GeminiBackend` and `BedrockBackend` built directly keep their own 120 s.
  - An explicit `timeout=` wins; otherwise `COGNO_CLOUD_TIMEOUT_S`, read per construction.
  - Why 30 s, and the declared cost (a reply needing more than 30 s of generation is cut), are
    written in `cogno_synapse/timeouts.py`.
  - Ollama is not governed by it: the factory keeps giving it 600 s, because a local model on
    CPU can take minutes.
- **ONE retry layer.** The SDK clients are built with `max_retries=0` (OpenAI, Anthropic,
  Groq). The retry layer is cogno-homeo's (`RetryPolicy` over `FallbackBackend`), which also
  holds the breaker. Bedrock already had `max_attempts: 0`.
- **The client is reused.** One SDK client per backend instance, built on the first call and
  reused by every call after it, per event loop (`_client_cache.LoopBoundClient`). An httpx pool
  is bound to its loop, so a new loop gets a new client.
  - `aclose()` closes it, on each backend and on `FallbackBackend` (each link).
  - Nothing of what the model reads changes: same request, same parameters.
- **Not changed:** the embedders (`OpenAIEmbedder` already reused its client and has no second
  retry layer), Gemini's client (built per call, the SDK is not installed here to test it),
  Ollama's per-call `httpx` client.
- **Tests:** `tests/unit/test_cloud_timeouts_retries_client.py`, against a local fake HTTP
  server (loopback, no provider):
  - N calls open ONE connection;
  - a server that never answers is cut at the timeout, with ONE request received;
  - a provider that fails is asked exactly `RetryPolicy.max_retries + 1` times;
  - the defaults and the environment variable.

## Unreleased

Documentation only — no code, test or packaging change.

- `README.md`: the install line no longer says "httpx only" (the base install also needs
  `cogno-homeo`, and the OpenAI-compatible providers need the `openai` extra); `OllamaBackend`
  is said to be a plain `LLMBackend` (no `chat_with_tools`); new sections for the embedders and
  `create_embedder`, the three last-call readers (`cached_tokens_of`, `system_fingerprint_of`,
  `served_model_of`), what `OpenAIBackend` does with JSON mode, `reasoning_effort` and a cut
  reply, every environment variable the library reads, the CI commands, and an index of every
  document.
- `LOGGING.md`: rewritten in English from the log calls themselves — every line, its logger,
  level and fields. It used to say INFO is only the "call finished" line (the tool-call parser
  logs three more), that the raw response goes to DEBUG (no line logs it), that loggers are
  named by `__name__` (one module does), and it pointed at a file of another codebase.
- `docs/HOST_INTEGRATION.md`: the `kimi` and `grok` prefix aliases, `api_key=` and the
  placeholder rule, which timeout the factories pass (so `$COGNO_OLLAMA_TIMEOUT` does not reach
  them), the cloud embedders, `EmbeddingResponseError`, and the last-call readers.
- This file: the 0.1.3 entry below now lists what landed between 0.1.2 and the 0.1.3 bump.

## 0.1.3 — 2026-10-14

A JSON Schema can travel WITH the request. Inert: nothing in this package, and no
caller that exists, asks for one — every `generate` call is the request it was.

- `StructuredBackend`, a third optional protocol beside `ToolCallingBackend`:
  `schema_dialect(form)` + `generate_structured(system, prompt, *, schema, name,
  form)`. NEW members, not a new argument: `generate(system, prompt)` keeps its
  two-argument shape on every backend, wrapper and double.
- The form (`"open"` | `"strict"`, `SCHEMA_FORMS`) travels per CALL and has no
  default. Form → dialect per backend, never a demotion: OpenAI `open` →
  `openai_json_schema`, `strict` → `openai_strict`; Ollama `open` →
  `ollama_format`, `strict` → `None`; Anthropic, Gemini, Groq, Bedrock and every
  `base_url` endpoint → `None`; a `FallbackBackend` → `"chain"` when any link
  answers that form.
- `cogno_synapse.schema.to_dialect(schema, dialect)` — the pure conversion. The
  caller hands over one canonical schema; the LEAF converts, a chain does not.
  A keyword outside `DIALECT_KEYWORDS` is a `ValueError` before any request.
  That table is a working hypothesis, not a measurement of any provider.
- `cogno_synapse.openai_backend.response_format_for(schema, name, dialect)` builds
  the OpenAI parameter in one place (pure), and `SCHEMA_DIALECTS_REFUSED_BY_MODEL`
  — which models refuse which dialect — starts EMPTY: no probe has been run.
- The receipt: `schema_applied_of(backend)`, read immediately after the `await`
  like `cached_tokens_of` — a dialect, `"refused"`, or `None`.
- A 400 on a structured call is ONE repeat on the same backend without the
  schema (receipt `"refused"`), remembered per `(model, schema digest)` for 15
  minutes; it never reaches the failover loop, so no retry is spent and no
  breaker opens. A 429, a timeout or a 5xx propagates as before.
- `OllamaBackend` sends the schema in the `format` field of THAT call;
  `self.format` is never written.
- `BACKEND_SCHEMA_SUPPORT`: one row per class that implements `generate`
  (`structured` | `plain: <reason>`); a test derives the class list by AST.
- `OpenAIBackend.generate` and `OllamaBackend.generate` now run through a private
  helper each (`_complete`, `_post`); the request each sends is unchanged, pinned
  by literal requests in `tests/unit/test_structured_backend.py`.

Also in this version — landed between 0.1.2 and the 0.1.3 bump, and not listed when the
entry above was written:

- **BYOK key probe** (#21, #25, #26): `probe_api_key(provider, api_key)` and the
  `API_KEY_PROBES` table — a cost-free authenticated GET per provider. Fail-open: only a 401
  or a 403 reads invalid; anything else logs `event=byok_probe_inconclusive` (or
  `byok_probe_error`) and reads valid. A blank key is never trusted.
- **Cached prompt tokens** (#22): `cached_tokens_of(backend)`, the part of `tokens_in` OpenAI
  served from its own cache (`usage.prompt_tokens_details.cached_tokens`), forwarded by
  `FallbackBackend` from the link that ran. 0 means unknown or none.
- **Who served the call** (#28): `system_fingerprint_of(backend)` and `served_model_of(backend)`,
  reported by OpenAI and Groq on both the text and the tool path, `None` when the provider
  says nothing, forwarded by `FallbackBackend`.
- **OpenAI JSON mode** (#17, #18): `response_format={"type": "json_object"}` when the SYSTEM
  prompt contains "json" — never read from `prompt`, which can quote the contact — and never on
  a `base_url` endpoint or the reasoning series.
- **Reasoning models and tools** (#19): `reasoning_effort` (argument or
  `$OPENAI_REASONING_EFFORT`), sent only to the reasoning series and, by default, not at all.
  A tool call refused because reasoning is on is repeated once with `reasoning_effort="none"`,
  remembered per instance (`event=reasoning_tools_conflict`).
- **A cut reply is logged** (#15): `event=truncated_response` when `finish_reason` is `length`
  or `content_filter`.
- **Ollama embeddings are metered** (#23): `OllamaEmbedder` posts to `/api/embed`, which
  reports `prompt_eval_count`; on a 404/405 it falls back once per instance to the legacy
  `/api/embeddings` (no count) and logs `event=embed_endpoint_missing`.
- **Security**: the bracket form of the tool-call rescue fires only when the tag is alone on
  its line, so a bracket echoed in prose is never executed; `GeminiEmbedder` sends its key in
  the `x-goog-api-key` header instead of the URL.
- **CI** (#20, #27): one test step over `tests/`, pinned by
  `tests/unit/test_ci_runs_every_test_file.py`; a concurrency group per workflow and ref.

## 0.1.2 — 2026-08-04

The Ollama call timeout stops assuming a GPU.

- `$COGNO_OLLAMA_TIMEOUT` sets the per-call timeout for `OllamaBackend` and
  `OllamaEmbedder` (default 120 s, unchanged). Read per construction rather than
  at import, so a host or a test can set it after the module is loaded; an
  explicit `timeout=` argument still wins; a non-numeric or non-positive value
  logs and falls back rather than raising or silently removing the bound.

  120 s is right for a GPU box and short for ONE generation on an 8B model on
  CPU. That is not hypothetical: the nightly Ollama canaries in `cogno-anima`
  and `cogno-soma` both went red on `httpx.ReadTimeout` — cogno-anima at 40 of
  41 tests passing — with nothing wrong but the clock. Any host doing CPU-only
  inference hits the same wall.

## 0.1.1 — 2026-08-02

Embeddings gain the cloud. The `Embedder` protocol previously had exactly one
implementation, so any consumer wanting a cloud embedder had nothing to build.

- `OpenAIEmbedder` (`/embeddings`), `GeminiEmbedder` (REST, no extra dependency
  — httpx is already required) and `BedrockEmbedder` (Titan + Cohere, whose
  payload shapes differ, so the model id picks the adapter).
- `create_embedder("provider:model")`, mirroring `create_backend` for the other
  protocol. Deliberately returns ONE embedder, never a fallback chain: failing
  over mid-write mixes embedding spaces in a single column, and cosine across
  spaces is meaningless while still returning a plausible number.
- `dimensions` is honoured, which is what lets a cloud embedder drop into a
  store sized for a local one (a v3 OpenAI model at 768 needs no migration).
- `CachingEmbedder` now proxies the batch path; without it the wrapper hid the
  inner `embed_batch` and every consumer silently fell back to N sequential
  calls — the bulk re-embedding case is exactly the one that lost.
- Embedding providers are a CLOSED set (ollama, openai, gemini, bedrock).
  OpenAI-compatible prefixes are refused at construction: sharing
  `/chat/completions` says nothing about `/embeddings`. Chat routing unchanged.

## 0.1.0 — 2026-07-25

First public release on PyPI.

- Model-transport layer: structurally-typed backend protocols (`LLMBackend`,
  `ToolCallingBackend`, `Embedder`) + concrete implementations.
- Local Ollama backend/embedder; cloud backends (OpenAI, Anthropic, Groq,
  Gemini, Bedrock) as lazy-imported optional extras, plus OpenAI-compatible
  providers (DeepSeek, Kimi, Grok, OpenRouter, Together, Fireworks) via
  `base_url`.
- `create_backend("provider:model")` factory, bounded-LRU `CachingEmbedder`,
  and a resilient `FallbackBackend` chain running on the `cogno-homeo` kernel.
