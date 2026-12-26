# Logging

This library **emits** log records; the **host configures** them (handlers, format, level,
tenant context). Nothing here attaches a handler, sets a formatter or calls `basicConfig`.

## The convention

1. Every logger lives under `cogno_synapse`, so one call sets the level for the whole library:
   `logging.getLogger("cogno_synapse").setLevel(...)`.
2. A line states a fact as `key=value` pairs, formatted lazily
   (`logger.warning("event=… model=%s", model)`), and most lines open with `event=<name>`.
   Tenant, timestamp and channel are not in the message: a host that wants them stamps them on
   every record itself (a `logging.Filter` reading its own context).
3. Levels:
   - **ERROR** — never. A fatal failure is an exception and propagates; the host decides what to
     log.
   - **WARNING** — a condition the library recovered from or that the caller should know about:
     a missing key at construction, a retryable transport error just before it propagates, a
     refused schema, a cut reply, a cheap link that could not be added in front of a floor.
   - **INFO** — one line per finished text call (`generate_done`), one per tool-call rescue
     from text, and the embedder a process starts with (which one, and that its width fits).
   - **DEBUG** — the request trace, which carries the prompt. Development only: it holds user
     content and must stay off in a multi-tenant production deployment.
4. The API key is never logged, at any level.

## The loggers

| logger | module |
|---|---|
| `cogno_synapse.openai`, `cogno_synapse.anthropic`, `cogno_synapse.groq`, `cogno_synapse.gemini`, `cogno_synapse.bedrock` | the five cloud backends |
| `cogno_synapse.ollama` | `OllamaBackend` and `OllamaEmbedder` |
| `cogno_synapse.openai_embedder`, `cogno_synapse.gemini_embedder`, `cogno_synapse.bedrock_embedder` | the cloud embedders |
| `cogno_synapse.key_probe` | `probe_api_key` |
| `cogno_synapse.model_listing` | `LiveModels` |
| `cogno_synapse.tool_parsing` | `parse_tool_calls_from_text` |
| `cogno_synapse.selection` | the package `cogno_synapse.selection`: its floor, its router and its embedder. The choice of a key writes no line |

`cogno_synapse/_obs.py` has no logger of its own: its three helpers write to the logger of the
backend that calls them.

## Every line

| level | event | logger | fields | notes |
|---|---|---|---|---|
| DEBUG | `generate` | each backend | `provider model system_len prompt_len prompt` | the full **prompt** (not the system text); built only when DEBUG is on |
| INFO | `generate_done` | each backend | `provider model latency_ms tokens_in tokens_out` | the text path (`generate`) only; `chat_with_tools` emits no such line |
| WARNING | `generate_retryable` | each backend | `provider model status error` | a 429, 500, 502, 503 or 504 just before it propagates (a `FallbackBackend` may then fail over); `error` is the exception's class name, never its text |
| WARNING | `truncated_response` | `cogno_synapse.openai` | `provider model finish_reason` | `finish_reason` was `length` or `content_filter`; the text still travels on |
| WARNING | `reasoning_tools_conflict` | `cogno_synapse.openai` | `model` (prefixed `stage=LLM`) | the provider refused tools with reasoning on; the call is repeated with `reasoning_effort="none"` |
| WARNING | `model_refusal` | `cogno_synapse.openai` | `provider model` | on a structured call, the model declined; never the refusal's text |
| WARNING | `schema_refused` | `cogno_synapse.openai`, `cogno_synapse.ollama` | `provider model dialect schema_sha` | a 400 on a schema; the call is repeated without it. Never the schema, never the provider's error text |
| WARNING | `schema_unconvertible` | `cogno_synapse.openai`, `cogno_synapse.ollama` | `provider model dialect reason` | the schema cannot be said in the dialect; `reason` is the exception's class name. `to_dialect(schema, dialect)` raises the same error with the keyword and its path |
| WARNING | `bad_timeout_env` | `cogno_synapse.ollama` | `var value` (prefixed `stage=synapse`) | `$COGNO_OLLAMA_TIMEOUT` is not an integer; 120 s is used |
| WARNING | `embed_endpoint_missing` | `cogno_synapse.ollama` | `base_url` (prefixed `stage=synapse`): its scheme, host and port only, `unreadable` when it is not a plain HTTP address | this Ollama has no `/api/embed`; the legacy endpoint is used and embedding tokens meter as 0. Once per instance |
| WARNING | `byok_probe_error` | `cogno_synapse.key_probe` | `provider error` | the probe could not reach the provider; the key reads valid. `error` is the exception's class name, never its text: an HTTP client can quote the header that carries the key |
| WARNING | `byok_probe_inconclusive` | `cogno_synapse.key_probe` | `provider status` | any status ≥ 400 other than 401/403; the key reads valid |
| WARNING | `model_listing_unavailable` | `cogno_synapse.model_listing` | `provider status` or `provider error` | the listing answered another status than 200, answered 200 with no model id in it (`status=empty`), or the request failed; no model is refused and nothing is cached. `error` is the exception's class name, never its text |
| WARNING | `cloud_rung_unavailable` | `cogno_synapse.selection` | `reason spec` | no cheap link was put in front of the floor; `reason` is `not_allowed` (a local model, or a provider the caller does not let the platform pay for) or `no_key` |
| WARNING | `floor_rung_failed` | `cogno_synapse.selection` | `rung` | one attempt of a link of that chain failed; `rung` is its model. The error is not named: the chain hands over its text and not its class |
| WARNING | `selection_hook_failed` | `cogno_synapse.selection` | `error` | a function the caller passed to be told of something raised; `error` is the exception's class name |
| WARNING | `embed_width_unreadable` | `cogno_synapse.selection` | `using` | the configured width is no number, and the caller asked for the default then (`unchecked=True`) |
| WARNING | `embed_dimension_unverified` | `cogno_synapse.selection` | `error` | the embedder gave no vector to measure, and the caller let the process start (`allow_unverified=True`); `error` is the exception's class name and status, or `empty_vector` |
| INFO | `embedder_selected` | `cogno_synapse.selection` | `spec dimensions cache` | the embedder that was built |
| INFO | `embed_dimension_ok` | `cogno_synapse.selection` | `dimensions` | the embedder answers with the width of the store |
| WARNING | — | each cloud backend and embedder | — | prose, no `event=`: `<VAR> not set — … calls will fail` (Bedrock: `AWS credentials not fully set — … may fail`), at construction |
| INFO | — | `cogno_synapse.tool_parsing` | — | prose, no `event=`: `parse_tool_calls: <n> via XML tags` / `via inline JSON` / `via bracket tags`, when text yields tool calls |

## What a line can carry that this library did not write

- `generate` (DEBUG) carries the prompt, which is the caller's and may be the contact's.
- `bad_timeout_env` prints the variable's value (`%r`), which is the operator's own setting. So is the
  `spec` of `cloud_rung_unavailable` and of `embedder_selected`: a `provider:model` the caller configured.
- The HTTP client has loggers of its own: `httpx` writes the URL of each request at INFO, and
  `httpcore` the steps of it at DEBUG, with the header it refused when there is one. `probe_api_key`
  sends the key in a header and never in the URL, and makes no request with a key that a header
  cannot carry, so none of those lines has the key (`tests/unit/test_key_probe.py`).
- A `base_url` can carry `user:password@`. `OllamaBackend`, `OllamaEmbedder`, `OpenAIBackend` and
  `OpenAIEmbedder` take them out of the URL and send them as the `Authorization` header they stand for,
  so no line has them: not `httpx`'s at INFO, not the OpenAI SDK's or `httpcore`'s at DEBUG
  (`tests/unit/test_base_url_password.py` reads every line of the root logger). A `base_url` with an `@`
  anywhere else, as when the password has an unescaped `/`, is refused at construction by an error that
  does not quote it. An address that an SDK reads from the environment by itself (`OPENAI_BASE_URL`)
  never passes through this library: put no password in it.

Everything else is a closed name, a count, a status, a model id or a digest.

An exception this library caught is named by its class and its status, in a log line and in the
message of the error it raises instead (`InvalidAPIKeyError`). Its text is the provider's, and it can
quote the key it refused. No such error is raised `from` the provider's exception either: a
traceback would print it. `tests/unit/test_no_foreign_text_in_logs.py` reads every log call and every
`raise` of the package from its source and refuses one that carries it.

`tests/unit/test_logging_catalogue.py` reads the events and the loggers from the source and compares
them with the two tables above.
