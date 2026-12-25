"""
cogno_synapse.openai_backend — OpenAI-compatible LLM backend.

OpenAI Chat Completions API (gpt-4o, gpt-4o-mini, o-series, …). Implements
``LLMBackend`` + ``ToolCallingBackend`` (native function calling).

Adapted from the parent Cogno backend: stdlib logging (no infra logger), no
tenant contextvar (the host owns key rotation), and — per cogno-anima's
errors-propagate contract — it **raises** on transport/auth failure instead of
returning ``("", 0, 0)`` (a ``FallbackBackend`` catches and tries the next).

Optional dependency: ``pip install "cogno-anima[openai]"`` (or ``openai``).
"""

from __future__ import annotations

import os
import time
import json
import logging
from typing import Any, Mapping, Optional

from cogno_synapse._address import refuse_misplaced_password, without_password
from cogno_synapse._client_cache import LoopBoundClient
from cogno_synapse.errors import InvalidAPIKeyError
from cogno_synapse.timeouts import SDK_MAX_RETRIES, cloud_timeout
from cogno_synapse.schema import (SCHEMA_NAME_RE, SCHEMA_REFUSED, SchemaRefusals, dialect_for,
                                  is_invalid_request, schema_digest, to_dialect)
from cogno_synapse.tool_parsing import parse_tool_calls_from_text
from cogno_synapse._obs import error_label, log_done, log_request, warn_if_retryable

logger = logging.getLogger("cogno_synapse.openai")

#: Model-name prefix → the schema dialects a capability PROBE showed that model refuses.
#: EMPTY, and that is a statement: no probe has been run against any model, so nothing is known
#: to be refused and nothing is assumed to be. ``OpenAIBackend.schema_dialect`` reads it; a row is
#: added only with the measurement that justifies it. A model that refuses a dialect with no row
#: here still costs nothing but one failed round trip per fifteen minutes — the 400 degrades to a
#: call without the schema (see ``generate_structured``).
SCHEMA_DIALECTS_REFUSED_BY_MODEL: "dict[str, frozenset[str]]" = {}


def response_format_for(schema: Mapping[str, Any], name: str, dialect: str) -> dict:
    """The ``response_format`` a structured call sends: the canonical ``schema`` in ``dialect``.

    PURE, and the ONE place the parameter is built — ``generate_structured`` calls it, and a
    capability probe that wants to send exactly what production would send calls it too, instead
    of assembling a second copy. Raises ``ValueError`` (before any request) for a dialect that is
    not one of OpenAI's two, for a ``name`` outside the provider's rule, and for whatever
    ``to_dialect`` refuses.
    """
    if dialect not in ("openai_json_schema", "openai_strict"):
        raise ValueError(f"{dialect!r} is not an OpenAI schema dialect")
    if not isinstance(name, str) or not SCHEMA_NAME_RE.match(name):
        raise ValueError("schema name is outside the provider's rule")
    return {"type": "json_schema", "json_schema": {
        "name": name, "strict": dialect == "openai_strict", "schema": to_dialect(schema, dialect)}}


def _warn_if_truncated(resp: object, model: str) -> bool:
    """Log when the PROVIDER says it cut the response. Returns whether it did.

    ``finish_reason`` is "length" when the answer hit the token ceiling and "content_filter"
    when it was cut for policy. Both arrive as an ordinary successful response with a shorter
    string — no exception, no type difference — so a truncation is only ever discovered later,
    by whatever chokes on the fragment, and reported as that thing instead.
    """
    try:
        reason = str(getattr(resp.choices[0], "finish_reason", "") or "")  # type: ignore[attr-defined]
    except (AttributeError, IndexError):
        return False
    if reason in ("length", "content_filter"):
        logger.warning("event=truncated_response provider=openai model=%s finish_reason=%s",
                       model, reason)
        return True
    return False


def _wants_json(system: str) -> bool:
    """O CHAMADOR pediu JSON — lendo só o system prompt, que é nosso.

    A primeira versão lia também o `prompt`, e ali mora texto do contato: o prompt da voz
    do SUPEREGO embute `# User request\n"{ctx.user_input}"` literalmente. Com isso um cliente
    que escrevesse "me manda em json" — ou só citasse `config.json` — flipava uma chamada de
    PROSA para `json_object` e recebia um objeto JSON como resposta. Entrada do usuário
    decidindo parâmetro de API é o defeito, não a redação.

    A regra da OpenAI (a palavra "json" tem de aparecer nas mensagens) continua satisfeita: os
    prompts de NOUMENO e NER a trazem no system, que é onde deve estar — quem pede o formato é
    o estágio, não quem conversa.
    """
    return "json" in (system or "").lower()


def _cached_prompt_tokens(usage: object) -> int:
    """The part of ``prompt_tokens`` OpenAI served from its own prompt cache, or 0.

    ``usage.prompt_tokens_details.cached_tokens``. It is a SUBSET of ``prompt_tokens`` (not an
    extra amount), which is what lets a meter price it separately — measured live 2026-09-03,
    a second call with the same prefix reported 2432 cached of 2625.

    Reads defensively and never raises: an OpenAI-COMPATIBLE endpoint reached through
    ``base_url`` (DeepSeek, Moonshot, OpenRouter, …) may omit the block entirely or name its
    counter something else, and a missing count must degrade to 0 — priced at the full input
    rate, exactly as before — not take the turn down.
    """
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None:
        return 0
    if isinstance(details, dict):          # some compatible SDKs hand back a plain dict
        value = details.get("cached_tokens", 0)
    else:
        value = getattr(details, "cached_tokens", 0)
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _provider_string(resp: object, attribute: str) -> str | None:
    """A per-call identifier the provider stamped on the response, or ``None``.

    Serves ``system_fingerprint`` (which backend configuration answered) and ``model`` (which
    snapshot the alias resolved to). Both are read the SAME way and degrade the same way,
    because both are only ever compared to the value from another call.

    Defensive, exactly like ``_cached_prompt_tokens`` above and for the same reason: an
    OpenAI-COMPATIBLE endpoint reached through ``base_url`` usually omits ``system_fingerprint``
    entirely, and a missing identifier must read as "the provider did not say" — never take the
    turn down. A blank or whitespace-only echo is also ``None``: two blanks comparing equal
    would claim two calls shared a backend when neither named one.
    """
    if isinstance(resp, dict):          # some compatible SDKs hand back a plain dict
        value = resp.get(attribute)
    else:
        value = getattr(resp, attribute, None)
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _is_auth_error(exc: Exception) -> bool:
    if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    return status in (401, 403)


class OpenAIBackend:
    """Backend for OpenAI's Chat Completions API."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        timeout: float | None = None,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        # 30 s unless told otherwise (``cogno_synapse.timeouts``: why, and how to steer it).
        self.timeout = timeout if timeout is not None else cloud_timeout()
        # ONE SDK client per instance (and per event loop), reused by every call: a client per
        # call paid a new TCP+TLS handshake each time (``cogno_synapse._client_cache``).
        self._clients = LoopBoundClient(self._new_client)
        # Reasoning budget for the o-series/gpt-5 models. Default None = SEND NOTHING and let
        # the provider apply its own default. A library-wide "low" would quietly re-tune every
        # consumer's quality/cost trade-off on upgrade — the opposite of what a transport layer
        # is allowed to decide. Opt in per instance, or deployment-wide via the env var.
        self.reasoning_effort = reasoning_effort or os.getenv("OPENAI_REASONING_EFFORT") or None
        # Point at any OpenAI-compatible endpoint (DeepSeek, Moonshot/Kimi, xAI,
        # OpenRouter, Together, Fireworks, …). None → OpenAI's default base URL.
        # Kept as it was given; a user and a password in it are sent as a header (``_new_client``).
        refuse_misplaced_password(base_url or "")
        self.base_url = base_url
        # Learned once per instance: an affected model fails EVERY tool call, and the EGO
        # reuses one backend across 5–8 steps plus correction retries. Rediscovering the
        # conflict each time buys nothing and costs a full failed round-trip per step.
        self._tools_need_effort_none = False
        # Prompt tokens the provider served from its own cache on the LAST call — 0 until one
        # runs, and reset to 0 at the top of every call so a raised request can never leave a
        # stale number for the next one to be billed by. Read it through
        # ``cogno_synapse.cached_tokens_of``; the contract for reading it safely is there.
        self.last_cached_tokens = 0
        # The provider's identifier for the backend configuration that served the LAST call,
        # and the model id it echoed back — None until one runs, and reset to None at the top
        # of every call so a raised request can never leave a stale one behind. A stale
        # fingerprint is worse than none: it is a false statement about WHO answered, and the
        # only thing these values are for is being compared with the next call's. Read them
        # through ``cogno_synapse.system_fingerprint_of`` / ``served_model_of``; the contract
        # for reading them safely is there.
        self.last_system_fingerprint: str | None = None
        self.last_served_model: str | None = None
        # The RECEIPT of the last call's schema — a dialect (it travelled), "refused" (asked for,
        # did not travel) or None (no schema). Written at the END of every text call (see
        # ``generate``), so a plain call can never be read with a structured call's receipt.
        # Read it through ``cogno_synapse.schema_applied_of``, immediately after the await.
        self.last_schema_dialect: str | None = None
        # What THIS instance remembers about schemas the provider refused (model + digest, for
        # fifteen minutes). Per instance, like ``_tools_need_effort_none``: a refused schema
        # would otherwise cost a failed round trip on every call that carries it.
        self._schema_refusals = SchemaRefusals()
        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set — OpenAI calls will fail")

    @property
    def _is_o_series(self) -> bool:
        m = self.model.lower()
        return m.startswith(("o1", "o3", "o4", "gpt-5"))

    def _supports_json_mode(self) -> bool:
        """`response_format={"type":"json_object"}` só vale para a API da OpenAI.

        A classe serve TAMBÉM os compatíveis (DeepSeek, Moonshot, xAI, OpenRouter, Together,
        Fireworks) via `base_url`, e nem todos aceitam o parâmetro — mandar às cegas trocaria um
        JSON malformado ocasional por um 400 em todo turno, que é bem pior. Sem `base_url` =
        OpenAI de verdade.

        Fora também a série de raciocínio (o1/o3/o4/gpt-5): ela já tem tratamento próprio de
        parâmetros aqui (`max_completion_tokens` em vez de `max_tokens`, sem `temperature`), e
        mandar `response_format` a um modelo que o recusa troca um JSON malformado ocasional
        por um 400 em TODO turno — a mesma troca ruim que o guard de `base_url` evita.
        """
        return not self.base_url and not self._is_o_series

    def _token_limit_kwargs(self) -> dict:
        key = "max_completion_tokens" if self._is_o_series else "max_tokens"
        return {key: self.max_tokens}

    def _client(self):
        """This instance's SDK client — built once, reused (``LoopBoundClient``)."""
        return self._clients.get()

    def _new_client(self):
        try:
            import openai
        except ImportError as exc:
            raise ImportError(
                'openai not installed. Run: pip install "cogno-anima[openai]"'
            ) from exc
        # max_retries=0: the ONE retry layer is the host's (cogno-homeo, with its breaker).
        kwargs: dict = {"api_key": self.api_key, "timeout": self.timeout,
                        "max_retries": SDK_MAX_RETRIES}
        if self.base_url:
            # The SDK's own default is `Authorization: Bearer <api_key>`: a header given here wins, as
            # the basic authentication that httpx reads from a URL did.
            kwargs["base_url"], headers = without_password(self.base_url)
            if headers:
                kwargs["default_headers"] = headers
        return openai.AsyncOpenAI(**kwargs)

    async def aclose(self) -> None:
        """Close the cached SDK client (a host calls it at shutdown)."""
        await self._clients.aclose()

    async def generate(self, system: str, prompt: str) -> tuple[str, int, int]:
        result = await self._complete(system, prompt, None)
        # The receipt is written HERE, after the last suspension point of the call (``_complete``
        # returns the provider's answer), and nothing awaits between this line and the
        # caller's next statement. Written any earlier, a structured call finishing on this same
        # instance in between would leave ITS dialect for this plain call to be read with.
        self.last_schema_dialect = None
        return result

    def schema_dialect(self, form: str) -> Optional[str]:
        """The dialect this backend carries a ``form`` schema in, or ``None``.

        ``open`` → ``openai_json_schema``, ``strict`` → ``openai_strict``. ``None`` through
        ``base_url`` (the OpenAI-compatible endpoints share ``/chat/completions`` and say nothing
        about ``response_format``; sending it blind is a 400 on every turn, the same reason
        ``_supports_json_mode`` excludes them), and for a model a probe showed refuses that
        dialect (``SCHEMA_DIALECTS_REFUSED_BY_MODEL``).
        """
        if self.base_url:
            return None
        dialect = dialect_for("openai", form)
        if dialect is None:
            return None
        model = self.model.lower()
        for prefix, refused in SCHEMA_DIALECTS_REFUSED_BY_MODEL.items():
            if model.startswith(prefix.lower()) and dialect in refused:
                return None
        return dialect

    async def generate_structured(
        self, system: str, prompt: str, *, schema: Mapping[str, Any], name: str, form: str,
    ) -> tuple[str, int, int]:
        """``generate`` with the canonical ``schema`` sent as ``response_format`` in the dialect of
        ``form``. ``system`` and ``prompt`` reach the provider exactly as ``generate`` sends them.

        The receipt (``cogno_synapse.schema_applied_of``) says what travelled:

        * no dialect for this form → today's ``generate``, receipt ``None``;
        * the schema cannot be said in the dialect (``ValueError`` from ``to_dialect``, or a
          ``name`` the provider's rule refuses) → today's ``generate``, receipt ``"refused"``;
        * the provider answers 400 → ONE repeat here, without the schema, receipt ``"refused"``,
          and this instance does not send that schema to that model again for fifteen minutes.
          The failover loop above never sees it: no retry spent, no breaker opened;
        * anything else that fails — a 429, a timeout, a 5xx, a rejected key — propagates
          untouched, exactly as it does from ``generate``.

        The model's own refusal (the strict mode may answer with ``refusal`` and no content)
        comes back as the empty string, which the caller already reads as an unreadable reply.
        """
        dialect = self.schema_dialect(form)
        if dialect is None:
            return await self.generate(system, prompt)
        try:
            response_format = response_format_for(schema, name, dialect)
        except ValueError as exc:
            logger.warning("event=schema_unconvertible provider=openai model=%s dialect=%s reason=%s",
                           self.model, dialect, type(exc).__name__)
            return await self._without_the_schema(system, prompt)
        # The digest is of the schema AS IT IS SENT (so the two dialects of one canonical schema
        # are remembered apart), and it is the only thing of the schema a log line carries.
        sha = schema_digest(response_format["json_schema"]["schema"])
        if self._schema_refusals.refused(self.model, sha):
            return await self._without_the_schema(system, prompt)
        try:
            result = await self._complete(system, prompt, response_format)
        except Exception as exc:
            if not is_invalid_request(exc):
                raise
            # Never the schema and never the provider's error text: the first is long and the
            # second can quote the request. The digest names the schema; the status is the fact.
            logger.warning("event=schema_refused provider=openai model=%s dialect=%s schema_sha=%s",
                           self.model, dialect, sha)
            result = await self._without_the_schema(system, prompt)
            # Remembered only once the SAME call went through without it: a 400 that repeats
            # without the schema was never about the schema, and raises above instead.
            self._schema_refusals.remember(self.model, sha)
            return result
        self.last_schema_dialect = dialect              # after the call's last suspension point
        return result

    async def _without_the_schema(self, system: str, prompt: str) -> tuple[str, int, int]:
        """Today's ``generate``, with the receipt of a schema that was asked for and did not go."""
        result = await self.generate(system, prompt)
        self.last_schema_dialect = SCHEMA_REFUSED       # no await between the line above and this
        return result

    async def _complete(
        self, system: str, prompt: str, response_format: Optional[dict],
    ) -> tuple[str, int, int]:
        """One Chat Completions text call. ``response_format=None`` is ``generate``, byte for byte:
        the JSON-mode rule below decides, as it always did. A dict is a structured call's own
        ``response_format`` and replaces that rule — nothing else about the request differs."""
        client = self._client()
        kwargs: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
            **self._token_limit_kwargs(),
        }
        if self._is_o_series and self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None and not self._is_o_series:
            kwargs["temperature"] = self.temperature
        # JSON MODE quando o prompt pede JSON. Sem isso o modelo devolve JSON "quase válido" e
        # o estágio derruba o turno do cliente: medido 2026-08-19, `StageParseError` no NOUMENO
        # em 12,5% dos cenários do closer_bench com gpt-4o-mini, intermitente, sempre no
        # `context_turn`, sempre por volta do caractere 211. O provedor devolveu `finish_reason`
        # normal — não era corte de stream nem teto de tokens, era JSON malformado mesmo, e o
        # retry de truncamento (que existe) gastava uma segunda chamada para falhar igual.
        #
        # O gatilho NÃO é heurística frouxa: a própria OpenAI RECUSA `json_object` se a palavra
        # "json" não aparecer nas mensagens, então a condição que checamos é a mesma que a API
        # impõe. Um prompt que não pede JSON não entra no modo, e nada muda para ele.
        if response_format is not None:
            kwargs["response_format"] = response_format
        elif _wants_json(system) and self._supports_json_mode():
            kwargs["response_format"] = {"type": "json_object"}
        log_request(logger, "openai", self.model, system, prompt)
        self.last_cached_tokens = 0
        self.last_system_fingerprint = None
        self.last_served_model = None
        self.last_schema_dialect = None
        try:
            t0 = time.perf_counter()
            resp = await client.chat.completions.create(**kwargs)
            usage = resp.usage
            tokens_in = usage.prompt_tokens if usage else 0
            tokens_out = usage.completion_tokens if usage else 0
            self.last_cached_tokens = _cached_prompt_tokens(usage)
            self.last_system_fingerprint = _provider_string(resp, "system_fingerprint")
            self.last_served_model = _provider_string(resp, "model")
            log_done(logger, "openai", self.model, t0, tokens_in, tokens_out)
            # A cut response is indistinguishable from a complete one at this layer — same
            # shape, same type, no exception — so it travels on and fails much later, where
            # the damage is diagnosed as something else. Measured 2026-08-04: a NOUMENO
            # payload arrived ending mid-string ("…about the volume of c"), raised
            # StageParseError, and killed the user's turn; the report said "bad JSON", which
            # is what the parser saw and not what happened. `finish_reason` is the provider
            # telling us plainly, and nothing read it.
            #
            # A WARNING, not an exception: the caller may still salvage a truncated answer
            # (a prose reply loses its tail, not its meaning), and raising here would turn a
            # degraded turn into a dead one. What it buys is a log line naming the cause, at
            # the only layer that can see it.
            _warn_if_truncated(resp, self.model)
            message = resp.choices[0].message
            if response_format is not None and getattr(message, "refusal", None):
                # The MODEL declined (a structured reply may carry `refusal` and no content).
                # Not a new branch: the empty string travels on and is read as an unreadable
                # reply. This line is what makes it countable — never the refusal's text.
                logger.warning("event=model_refusal provider=openai model=%s", self.model)
            return (message.content or "", tokens_in, tokens_out)
        except Exception as exc:
            if _is_auth_error(exc):
                raise InvalidAPIKeyError(
                    f"OPENAI_API_KEY invalid/rejected (model={self.model}): {error_label(exc)}"
                ) from None
            warn_if_retryable(logger, "openai", self.model, exc)
            raise

    async def chat_with_tools(
        self, messages: list[dict], tools: list[dict], tool_choice=None,
    ) -> tuple[dict, int, int]:
        client = self._client()
        self.last_cached_tokens = 0
        self.last_system_fingerprint = None
        self.last_served_model = None
        self.last_schema_dialect = None          # a tool call carries no schema
        kwargs: dict = {"model": self.model, "messages": messages, **self._token_limit_kwargs()}
        if tools:
            kwargs["tools"] = tools
        if tool_choice is not None and tools:
            kwargs["tool_choice"] = tool_choice
        if self.temperature is not None and not self._is_o_series:
            kwargs["temperature"] = self.temperature
        if self._is_o_series and self.reasoning_effort and not self._tools_need_effort_none:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self._tools_need_effort_none and tools:
            kwargs["reasoning_effort"] = "none"
        try:
            try:
                resp = await client.chat.completions.create(**kwargs)
            except Exception as exc:
                # Some reasoning models refuse function tools while reasoning is on, and say so
                # precisely: "Function tools with reasoning_effort are not supported for
                # <model> in /v1/chat/completions. To use function tools, use /v1/responses or
                # set reasoning_effort to 'none'." Measured 2026-08-20 on gpt-5.6-luna/terra/sol
                # — every EGO turn on those models died with a 400 while gpt-5/-mini/-nano and
                # the 5.4 family were unaffected.
                #
                # RETRY on the provider's own instruction rather than hardcoding a model list:
                # the constraint belongs to the model, not to a name we can enumerate, and a
                # future model with the same rule works without another release. Applied ONLY
                # here, so ``generate`` (NOUMENO/NER/voice) keeps full reasoning — the trade is
                # made where tools are required, not everywhere.
                if not _is_reasoning_tools_conflict(exc):
                    raise
                logger.warning(
                    "stage=LLM event=reasoning_tools_conflict model=%s — retrying with "
                    "reasoning_effort='none' (the provider's stated remedy)", self.model)
                kwargs["reasoning_effort"] = "none"
                resp = await client.chat.completions.create(**kwargs)
                self._tools_need_effort_none = True      # don't pay the 400 again
            msg = resp.choices[0].message
            usage = resp.usage
            tokens_in = usage.prompt_tokens if usage else 0
            tokens_out = usage.completion_tokens if usage else 0
            self.last_cached_tokens = _cached_prompt_tokens(usage)
            self.last_system_fingerprint = _provider_string(resp, "system_fingerprint")
            self.last_served_model = _provider_string(resp, "model")
            _warn_if_truncated(resp, self.model)
            result: dict = {"content": msg.content or ""}
            if msg.tool_calls:
                result["tool_calls"] = [_openai_tool_call(tc) for tc in msg.tool_calls]
            elif result["content"]:
                rescued = parse_tool_calls_from_text(result["content"], tools)
                if rescued:
                    result["tool_calls"] = rescued
            return result, tokens_in, tokens_out
        except Exception as exc:
            if _is_auth_error(exc):
                raise InvalidAPIKeyError(
                    f"OPENAI_API_KEY invalid/rejected (model={self.model}): {error_label(exc)}"
                ) from None
            raise

    def supports_native_tools(self) -> bool:
        return True


def _is_reasoning_tools_conflict(exc: Exception) -> bool:
    """The provider refusing function tools because reasoning is enabled.

    Matched on the error's own ``param``/message rather than on a model-name list: the rule is
    the model's, and enumerating names means the next model with it fails in production until
    someone notices. Both signals must point at reasoning AND tools, so an unrelated 400 that
    happens to mention one of the words does not trigger a pointless retry.
    """
    low = str(exc).lower()
    # The TOOLS half is what separates "reasoning conflicts with tools" (retry helps) from
    # "this endpoint does not accept reasoning_effort at all" (retry re-sends the very
    # parameter just rejected — a guaranteed second 400, double latency, and the caller ends
    # up seeing the retry's error instead of the original). An OpenAI-COMPATIBLE endpoint
    # reached through ``base_url`` returns exactly that second shape, and the SDK sets
    # ``param='reasoning_effort'`` on BOTH — so the param alone cannot be the trigger.
    if "function tools" not in low:
        return False
    return ("reasoning_effort" in low
            or str(getattr(exc, "param", "") or "") == "reasoning_effort")


def _openai_tool_call(tc) -> dict:
    args = tc.function.arguments
    return {
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.function.name,
            "arguments": args if isinstance(args, str) else json.dumps(args),
        },
    }

