"""
cogno_synapse.gemini_backend — Google Gemini LLM backend (google-genai SDK).

Implements ``LLMBackend`` + ``ToolCallingBackend``. Converts the unified
OpenAI-format messages/tools to Gemini's ``FunctionDeclaration``/``Content``/
``Part`` shapes internally. Raises on transport/auth failure.

Optional dependency: ``pip install "cogno-anima[gemini]"`` (or ``google-genai``).
"""

from __future__ import annotations

import os
import json
import time
import logging

from cogno_synapse._client_cache import LoopBoundClient
from cogno_synapse.errors import InvalidAPIKeyError
from cogno_synapse.tool_parsing import parse_tool_calls_from_text
from cogno_synapse._obs import error_label, log_done, log_request, warn_if_retryable
from cogno_synapse._system_text import system_text_of

logger = logging.getLogger("cogno_synapse.gemini")


def _proto_to_plain(obj):
    """``json.dumps(default=...)`` hook: deep-convert google-genai proto containers
    (``MapComposite`` → dict, ``RepeatedComposite`` → list) that ``dict()`` leaves nested."""
    if hasattr(obj, "items"):
        return dict(obj)
    try:
        return list(obj)
    except TypeError:
        return str(obj)


def _is_auth_error(exc: Exception) -> bool:
    if type(exc).__name__ in ("AuthenticationError", "PermissionDenied", "Unauthenticated"):
        return True
    status = (getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
              or getattr(exc, "code", None))
    if status in (401, 403, 16):  # 16 = gRPC UNAUTHENTICATED
        return True
    msg = str(exc).lower()
    return any(s in msg for s in ("api key not valid", "api_key_invalid", "permission denied"))


class GeminiBackend:
    """Backend for Google's Gemini API."""

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        timeout: float = 120,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        # ONE genai client per instance (and per event loop), reused by every call: a client per
        # call built a fresh connection pool each time (``cogno_synapse._client_cache``).
        self._clients = LoopBoundClient(self._new_client)
        if not self.api_key:
            logger.warning("GEMINI_API_KEY not set — Gemini calls will fail")

    def _new_client(self):
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                'google-genai not installed. Run: pip install "cogno-anima[gemini]"'
            ) from exc
        return genai.Client(api_key=self.api_key)

    def _client(self):
        """This instance's genai client — built once, reused (``LoopBoundClient``)."""
        return self._clients.get()

    async def aclose(self) -> None:
        """Close the cached genai client (a host calls it at shutdown)."""
        await self._clients.aclose()

    async def generate(self, system: str, prompt: str) -> tuple[str, int, int]:
        client = self._client()
        config: dict = {"max_output_tokens": self.max_tokens}
        if self.temperature is not None:
            config["temperature"] = self.temperature
        if system:
            config["system_instruction"] = system
        log_request(logger, "gemini", self.model, system, prompt)
        try:
            t0 = time.perf_counter()
            resp = await client.aio.models.generate_content(
                model=self.model, contents=prompt, config=config)
            usage = getattr(resp, "usage_metadata", None)
            tokens_in = getattr(usage, "prompt_token_count", 0) if usage else 0
            tokens_out = getattr(usage, "candidates_token_count", 0) if usage else 0
            log_done(logger, "gemini", self.model, t0, tokens_in, tokens_out)
            return (resp.text or "", tokens_in, tokens_out)
        except Exception as exc:
            if _is_auth_error(exc):
                raise InvalidAPIKeyError(
                    f"GEMINI_API_KEY invalid/rejected (model={self.model}): {error_label(exc)}"
                ) from None
            warn_if_retryable(logger, "gemini", self.model, exc)
            raise

    async def chat_with_tools(self, messages, tools, tool_choice=None):
        try:
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                'google-genai not installed. Run: pip install "cogno-anima[gemini]"'
            ) from exc
        client = self._client()

        decls = [types.FunctionDeclaration(
            name=t.get("function", {}).get("name", ""),
            description=t.get("function", {}).get("description", ""),
            parameters=t.get("function", {}).get("parameters", {}),
        ) for t in tools]
        gemini_tools = [types.Tool(function_declarations=decls)]

        system_text, contents = self._convert_messages(messages, types)

        config: dict = {"max_output_tokens": self.max_tokens}
        if self.temperature is not None:
            config["temperature"] = self.temperature
        if system_text:
            config["system_instruction"] = system_text

        tool_config = None
        if tool_choice == "required":
            tool_config = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"))

        try:
            resp = await client.aio.models.generate_content(
                model=self.model, contents=contents,
                config=types.GenerateContentConfig(
                    tools=gemini_tools, tool_config=tool_config, **config),
            )
            usage = getattr(resp, "usage_metadata", None)
            result: dict = {"content": ""}
            tool_calls = []
            if resp.candidates and resp.candidates[0].content:
                for i, part in enumerate(resp.candidates[0].content.parts, start=1):
                    if getattr(part, "text", None):
                        result["content"] += part.text
                    elif getattr(part, "function_call", None):
                        fc = part.function_call
                        tool_calls.append({
                            "id": f"call_{i}", "type": "function",
                            "function": {"name": fc.name,
                                         # default= deep-converts nested proto (MapComposite/
                                         # RepeatedComposite) values that dict() only shallow-copies,
                                         # else json.dumps raises TypeError on nested args.
                                         "arguments": json.dumps(dict(fc.args) if fc.args else {},
                                                                 default=_proto_to_plain)},
                        })
            if tool_calls:
                result["tool_calls"] = tool_calls
            elif result["content"]:
                rescued = parse_tool_calls_from_text(result["content"], tools)
                if rescued:
                    result["tool_calls"] = rescued
            # Coerce token counts: Gemini returns None for these on blocked/partial responses,
            # which would poison StageMetrics arithmetic downstream.
            return (result,
                    int(getattr(usage, "prompt_token_count", 0) or 0) if usage else 0,
                    int(getattr(usage, "candidates_token_count", 0) or 0) if usage else 0)
        except Exception as exc:
            if _is_auth_error(exc):
                raise InvalidAPIKeyError(
                    f"GEMINI_API_KEY invalid/rejected (model={self.model}): {error_label(exc)}"
                ) from None
            raise

    @staticmethod
    def _convert_messages(messages, types):
        system_text = system_text_of(messages)
        contents = []
        # Gemini correlates a FunctionResponse to its call BY NAME, so a tool result must carry
        # the originating function's name (not a constant "tool_result", which breaks multi-turn
        # grounding — the model re-issues or ignores the call). Map tool_call_id → function name.
        id_to_name: dict = {}
        for m in messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    id_to_name[tc.get("id", "")] = tc.get("function", {}).get("name", "")
        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                continue                      # in ``system_text``
            elif role == "tool":
                fn_name = id_to_name.get(msg.get("tool_call_id", ""), "") or "tool_result"
                contents.append(types.Content(role="user", parts=[types.Part(
                    function_response=types.FunctionResponse(
                        name=fn_name, response={"result": msg.get("content", "")}))]))
            elif role == "assistant" and msg.get("tool_calls"):
                parts = []
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    args = func.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    parts.append(types.Part(function_call=types.FunctionCall(
                        name=func.get("name", ""), args=args)))
                contents.append(types.Content(role="model", parts=parts))
            elif role == "assistant":
                contents.append(types.Content(role="model",
                                              parts=[types.Part(text=msg.get("content", ""))]))
            else:
                contents.append(types.Content(role="user",
                                              parts=[types.Part(text=msg.get("content", ""))]))
        return system_text, contents

    def schema_dialect(self, form: str) -> None:
        """No schema travels with this provider's ``generate``: ``None`` for every form.

        The method answers; its absence would say nothing. There is deliberately NO
        ``generate_structured`` beside it, so this class does not satisfy ``StructuredBackend``
        and a stage calls ``generate`` exactly as it always did.
        """
        return None

    def supports_native_tools(self) -> bool:
        return True
