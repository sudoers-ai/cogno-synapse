# Host Integration Guide

How to wire `cogno-synapse` into a real application. The library ships the
**model transport**; the host owns **which model, which key, and the cost**. This
is the human-facing companion to `examples/host_min.py`.

> TL;DR — pick a backend (object or `"provider:model"` string) and an embedder,
> optionally wrap them in a `FallbackBackend`, and inject them into the cognitive
> stages. Backends **raise** on failure; the host catches/fails over/prices.

---

## 1. The boundary

| Concern | Owner |
| --- | --- |
| Backend protocols + concrete backends + factory + fallback | **synapse** |
| Resilience (circuit breaker / retry / metrics) | **cogno-homeo** (via `FallbackBackend`) |
| Reading a ladder: the model of a band, the rung above (`ModelLadder`) | **synapse** |
| Which model per role/tenant, the ladder's rungs, order and targets, when to climb | **host** |
| The shape of a BYOK key store (`ApiKeyStore`, its record, the mask), the validator over the probes | **synapse** |
| Where a tenant's key is stored, its encryption and rotation, which providers are offered, who may set one (no tenant-key contextvar here) | **host** |
| Token **counting** (raw `tokens_in/out`) | synapse (returned per call) |
| Token **pricing / billing** | **host** |

---

## 2. Backends & the factory

Every backend satisfies `LLMBackend` (`async generate(system, prompt) ->
(text, tokens_in, tokens_out)` + a `model` attr). Cloud backends also satisfy the
optional `ToolCallingBackend` (`chat_with_tools` + `supports_native_tools`) for
native function calling; a plain `LLMBackend` (a stub, the local Ollama default)
uses the text-fallback path (`<TOOL_CALL>` tags, parsed by
`parse_tool_calls_from_text`).

```python
from cogno_synapse import OllamaBackend, create_backend

gen = OllamaBackend(model="mistral:latest")          # local
gen = create_backend("openai:gpt-4o-mini")           # cloud (needs OPENAI_API_KEY)
gen = create_backend("deepseek:deepseek-chat")       # OpenAI-compatible via base_url
```

`create_backend("provider:model")` raises `MissingAPIKeyError` for a cloud
provider without a usable key (fail loudly, never silently degrade to a local
model the caller did not ask for). `api_key=` overrides the environment variable
(a per-tenant key, BYOK); a variable that is empty, `dummy`, or contains
`sk-proj-*` counts as missing. Supported prefixes: `openai`, `anthropic`,
`groq`, `gemini`, `bedrock`, the OpenAI-compatible set (`deepseek`, `moonshot`
and its alias `kimi`, `xai` and its alias `grok`, `openrouter`, `together`,
`fireworks`), and `ollama` (also the bare/unknown fallback; an empty string
builds Ollama `llama3.2`). There is deliberately **no `mistral:` prefix** — it would
clobber Ollama's `mistral:latest`; `create_backend("mistral:latest")` resolves to
Ollama. `OllamaBackend` itself is a plain `LLMBackend` (it has no
`chat_with_tools`), which is why it takes the text-fallback path below.

**Timeouts.** `create_backend` gives a CLOUD backend 30 s per call
(`timeouts.cloud_timeout()`: `$COGNO_CLOUD_TIMEOUT_S`, default 30) and an Ollama
backend 600 s, unless told otherwise; `create_embedder` passes `timeout=120`.
`$COGNO_OLLAMA_TIMEOUT` (default 120 s) is read only by an
`OllamaBackend`/`OllamaEmbedder` built WITHOUT a `timeout=`, so it does not reach
one built through the factories. Why 30 s, and its cost, are written in
`cogno_synapse/timeouts.py`.

**Retries and clients.** The cloud SDK clients never retry (`max_retries=0`): the
ONE retry layer is the host's `RetryPolicy` over `FallbackBackend` (cogno-homeo,
with its breaker). Each backend instance builds its client once and reuses it
(per event loop) — a cloud backend's SDK client and, since 0.1.5, the `httpx`
client of `OllamaBackend` and `OllamaEmbedder` and the genai client of
`GeminiBackend`; `aclose()` on a backend, an embedder or a `FallbackBackend`
closes it.

**Several system messages.** The list you give `chat_with_tools` may carry more than one,
anywhere in it: for example, who the assistant is at the top and, after the user's message, a
note about a call that already ran. The model receives them all. OpenAI, Groq and the
OpenAI-compatible endpoints take the list as it is. Anthropic, Bedrock and Gemini take the
system text outside the conversation: it is every system message, in order, with a blank line
between two. One alone is sent as it was written, and a blank one adds nothing. On these three the
model therefore reads a note before the conversation, wherever the note stands in your list, so a
note must say by itself what it is about: which call ran, and with what.

A system message in parts gives the text of its parts. Anthropic is the exception: a list of
text blocks that is the only system message goes as it is, with the cache markers you put in
it. Beside another system message, only its text goes.

Install only the SDKs you use:

```bash
pip install "cogno-synapse[openai]"     # or [anthropic|groq|gemini|bedrock|llm]
```

**An address with a password.** An Ollama behind basic authentication takes
`base_url="http://user:password@host:11434"`, and so does an OpenAI-compatible endpoint
(`OpenAIBackend`, `OpenAIEmbedder`). The two are sent as the `Authorization` header, which
for the second kind takes the place of the `api_key`, and the address is called without
them, so no log line and no error text has them; the one line that names the address
(`event=embed_endpoint_missing`) has its scheme, host and port. Percent-encode them (`/`
is `%2F`, `@` is `%40`): an `@` that does not end a user and a password raises
`httpx.InvalidURL` at construction, and the error does not quote the address. The attribute
`base_url` keeps what you passed: do not log it. Do not put a password in
`OPENAI_BASE_URL` either: the SDK reads that variable by itself.

### A tenant's own key (BYOK)

Implement `ApiKeyStore` over your database: `list_keys`, `upsert`, `delete` and `get_key`, one key per
(tenant, provider). Encrypt the value column, store `mask_key(api_key)` as the hint, and keep `id` and
`created_at` on a replacement; `InMemoryApiKeyStore` is the reference. When a key is saved, ask
`key_validator(...)` whether it is live and store the verdict. When a call is built, pass the value to
`create_backend(spec, api_key=await store.get_key(tenant_id, provider))`. A listing, a log line and an
audit entry take the record, never the value.

### Who pays (`cogno_synapse.selection`)

`create_backend(spec, api_key=None)` reads the installation's key: a tenant's key that was not found becomes
the platform's bill without a word. This package decides first who pays, and refuses a call nobody pays for.

| Concern | Owner |
| --- | --- |
| Which key a call leaves with, and the record of whose it was | **synapse** (`choose_key`, `stamp_origin`) |
| Which providers have a place for a key; whether the platform may pay; what a turn does after a refusal | **host** (`KeyRules`, and the `except`) |
| The names of the settings and the stages they decide | **host** (`StageKnobs`) |

```python
from cogno_homeo import RetryPolicy
from cogno_synapse.selection import ApiKeySecrets, KeyRules, ModelRouter, StageKnobs

STAGES = {"draft": StageKnobs(models=("draft_model", "general_model"))}
rules = KeyRules(offered=("openai", "anthropic", "xai"))
router = ModelRouter(ApiKeySecrets(store), stages=STAGES, rules=rules, retry=RetryPolicy(max_retries=1))
backends = await router.backends_for(tenant_id, saved_settings)      # {"draft_backend": …}
```

| What happened | Default | With the switch |
| --- | --- | --- |
| The tenant stored a key | the tenant pays | — |
| The tenant stored a key for `bedrock`, whose backend takes none | `MissingAPIKeyError` | — |
| The store answered `None` | `MissingAPIKeyError` | `platform_pays_without_key=True`: the platform pays, once the store answered `None` for every name of the provider, offered or not |
| No list (`offered`, `by_own_name`) has the provider, under any of its names | `MissingAPIKeyError`, and the store is not asked | `platform_pays_without_key=True`: the same, and a key found there is spent. With `platform_pays_unasked=True` too (**unsafe**) the store is not asked, and the platform pays |
| No store, or no `tenant_id` | `MissingAPIKeyError` | `platform_pays_without_tenant=True`: the platform pays, recorded as `None` |
| The store failed when it was asked | `KeyStoreUnavailableError` | none |
| The store holds a blank, or something that is no text | `KeyStoreUnavailableError` | `any_answer_is_a_key=True` (**unsafe**): it counts as the tenant's key |

* Catch both errors where the turn is assembled. A fallback to the platform's model there is a decision
  about who pays too: take it on purpose, and write it down.
* `KeyRules.offered` is the list of your console, without what is no model provider: a name that is not in
  `cloud_providers()`, letter by letter, is a `ValueError`. `grok` and `xai` (and `kimi` and `moonshot`) are
  one provider under two names: with both offered, a key stored under either serves both.
* The OpenAI SDK reads `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID` and, in recent versions,
  `OPENAI_CUSTOM_HEADERS`, and sends them beside a tenant's key too; `OPENAI_BASE_URL` is the address of
  `openai:` models. Leave the four unset where tenants' keys are spent.
* The key is read on every turn. `keep_first_key=True` (**unsafe**) reads it when a client is built and not
  again while the client is kept, and goes on spending a key the tenant has replaced.
* For a ledger: `origins_of(backends.values())` once per attempt, then `origin_for(model, origins)` per row.
  `"tenant"` and `"platform"` say whose credential was charged; `None` is a local model, or "not measured".
* A backend the platform builds for itself: `build_chosen(spec, KeyChoice(None, platform_origin(spec, rules)))`.
* The floor of a deployment: `cloud_first(floor, platform_cloud_rung(spec, allowed=…, timeout_s=…,
  unavailable=count))`. `allowed` lists the providers the platform agrees to pay for there.
* The embedder is one for everybody, and a cloud one is on the platform's key:
  `build_embedder(spec, dimensions=…)`, then `await verify_dimension(embedder, expected=…, spec=spec)`
  before the first row is written.

## 3. Embedder

```python
from cogno_synapse import OllamaEmbedder, CachingEmbedder

embedder = CachingEmbedder(OllamaEmbedder(model="nomic-embed-text:latest"))
```

`CachingEmbedder` wraps **any** `Embedder` with a bounded LRU (by lowercased text)
plus token/call accounting (`embedder.usage -> EmbeddingUsage`). Used by NOUMENO
(subject continuity) and ID (goal similarity) in `cogno-anima`.

The cloud embedders (`OpenAIEmbedder`, `GeminiEmbedder`, `BedrockEmbedder`) are
built by `create_embedder("provider:model", dimensions=…)`, the same grammar as
`create_backend`. It returns ONE embedder, never a chain — failing over mid-write
mixes embedding spaces in one column — and refuses any provider outside ollama,
openai, gemini and bedrock with `NotImplementedError` at construction.
`dimensions` is the width your vector store was built for; Ollama ignores it.

## 4. Resilient failover

`FallbackBackend` tries an ordered chain, first success wins, last error
propagates; it skips non-FC backends for `chat_with_tools`. Its loop runs over
`cogno-homeo`, so pass a breaker/retry/metrics to harden it (or nothing for the
historical behaviour):

```python
from cogno_synapse import FallbackBackend, create_backend
from cogno_homeo import CircuitBreaker, RetryPolicy

chain = FallbackBackend(
    [create_backend("openai:gpt-4o-mini"), create_backend("groq:llama-3.1-8b-instant")],
    breaker=CircuitBreaker(), policy=RetryPolicy(max_retries=2),
)
```

The business model ladder (which models in which order per tenant) is **host**
policy — synapse just runs the chain you build. `ModelLadder(catalog)` reads that
ladder for you (`route_for`, `next_tier`, `tiers`) and ships no catalog.

### A schema with the request (`StructuredBackend`)

A third optional protocol, probed like `ToolCallingBackend`. A backend that has
BOTH `schema_dialect(form)` and `generate_structured(system, prompt, *, schema,
name, form)` can send a JSON Schema with the request; `generate` is unchanged for
everyone.

| What | Rule |
| --- | --- |
| Probe | `schema_dialect_of(backend, form)` — the protocol AND a non-`None` answer from the closed `SCHEMA_ANNOUNCEMENTS`. Never raises. |
| Form | `"open"` or `"strict"` (`SCHEMA_FORMS`), per CALL, no default. |
| Schema | The canonical one. The leaf converts (`to_dialect`); a chain passes it on untouched. |
| Receipt | `schema_applied_of(backend)` right after the `await`: a dialect, `"refused"`, or `None`. |
| A 400 on the schema | One repeat on the same backend without it; receipt `"refused"`; remembered per `(model, schema digest)` for 15 minutes. Not seen by the failover loop. |
| 429 / timeout / 5xx | Propagate as from `generate`. |

**If you write a wrapper around a backend**, it is a sink: either define both
members on the CLASS and forward the schema to the backend that serves the call
(reading its receipt on the line after the `await` and exposing it as
`last_schema_dialect`), or define neither and stay a plain `LLMBackend`. Do not
forward through `__getattr__`: from Python 3.12 a `runtime_checkable` protocol
resolves members with `inspect.getattr_static`, which never calls it, so the
wrapper leaves the probe and the schema is dropped without a word.
`FallbackBackend` is the worked example; the per-backend table is in the README.

A chain answers `"chain"` when ANY link answers the form — not all, unlike the
native-tools announcement. The tool announcement picks the prompt, so one link
that cannot keep it breaks the turn; a schema travels outside the prompt, so a
link without a dialect serves the same call through `generate`.

## 5. Error contract

Backends **raise** on transport/auth failure rather than returning `("", 0, 0)`:
`InvalidAPIKeyError` (401/403) and `MissingAPIKeyError` are `SynapseError`
subclasses. Auth errors are config problems retry/fallback can't fix, so they're
typed apart from transient failures — surface them distinctly.

The message of an `InvalidAPIKeyError` names the provider's exception by its class and
its status (`AuthenticationError status=401`), never by its text, and a traceback of it
does not print the provider's either: that text can quote the key. The provider's
exception itself is still there for code, at `__context__`. An error this library does
not translate (a timeout, a 429, a 5xx) propagates as the SDK raised it, with the SDK's
text in it: log its class, not `str(exc)`.

`MissingAPIKeyError` comes from the two factories; a backend constructed directly
without its key only logs a WARNING. The third subclass, `EmbeddingResponseError`,
is raised by `OpenAIEmbedder` when the provider answered but the response cannot
be mapped back to the inputs — returning empty vectors instead would write silent
corruption into a store.

**Out of credit is not a rate limit.** Both arrive as a 429, and only the second clears on its
own. `no_credit_refusal(exc)` reads the whole chain of what you caught and returns the evidence
(`"insufficient_quota"`, `"http_402"`, …) or `""`. Ask it BEFORE you decide to fall back: a turn
that a fallback chain saved still says that an account ran dry. For a health page, hold one
`CreditLatch(window_s=…)` per process: `note(evidence)` where the exception is caught,
`status()` and `evidence()` where the page is served. It lives in the process, so a deployment
that serves the page from another one passes the fact along itself. The log line and who is told
are the host's.

**A model that is gone fails every call that names it.** `unavailable_class(exc)` returns the
class name of a provider's "not found / deprecated" error in the chain, or `""`. It does not say
which model: you know which one you asked for, and the provider's text is not the place to read it.
`LiveModels` finds the same fact before a call does: check a routing against
`(await live.listing(provider, key)).refuses(model)` when it is saved, and once a day after that.
Whose key asks, and which models a console offers, are the host's.

## 6. Tokens

`generate` returns `(text, tokens_in, tokens_out)` and `EmbeddingUsage` tracks
embedding tokens — synapse **produces** the counts. Aggregation per turn happens
in `cogno-anima` (`StageMetrics`/`PipelineContext`); **pricing/billing is the
host's**.

Three more facts about the LAST call are read per instance, each **immediately
after the `await`** that produced it, with no other `await` in between:
`cached_tokens_of(backend)` (the subset of `tokens_in` the provider served from its
own cache — OpenAI and the `base_url` endpoints that send it; 0 = unknown),
`system_fingerprint_of(backend)` and `served_model_of(backend)` (who served the
call — OpenAI and Groq; `None` = not said). A `FallbackBackend` forwards them from
the link that served the call. Price `cached_tokens` apart from the fresh input;
compare the other two between calls, never sum them.
