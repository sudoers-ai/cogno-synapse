"""
cogno_synapse.anthropic_backend — Anthropic Claude LLM backend (Messages API).

Implements ``LLMBackend`` + ``ToolCallingBackend``. Converts the unified
OpenAI-format messages/tools to Anthropic's format internally (tools as
``input_schema``, tool calls as ``tool_use`` content blocks, tool results as
``tool_result`` user blocks). Raises on transport/auth failure.

Optional dependency: ``pip install "cogno-anima[anthropic]"`` (or ``anthropic``).
"""

from __future__ import annotations

import os
import json
import time
import logging

from cogno_synapse._client_cache import LoopBoundClient
from cogno_synapse.errors import InvalidAPIKeyError
from cogno_synapse.timeouts import SDK_MAX_RETRIES, cloud_timeout
from cogno_synapse.tool_parsing import parse_tool_calls_from_text
from cogno_synapse._obs import error_label, log_done, log_request, warn_if_retryable
from cogno_synapse._system_text import system_text_of

logger = logging.getLogger("cogno_synapse.anthropic")


def _is_auth_error(exc: Exception) -> bool:
    if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    return status in (401, 403)


class AnthropicBackend:
    """Backend for Anthropic's Messages API. `system` is a top-level param."""

    def __init__(
        self,
        model: str = "claude-3-haiku-20240307",
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        timeout: float | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        # 30 s unless told otherwise (``cogno_synapse.timeouts``: why, and how to steer it).
        self.timeout = timeout if timeout is not None else cloud_timeout()
        # ONE SDK client per instance (and per event loop), reused by every call
        # (``cogno_synapse._client_cache``).
        self._clients = LoopBoundClient(self._new_client)
        if not self.api_key:
            logger.warning("ANTHROPIC_API_KEY not set — Anthropic calls will fail")

    def _client(self):
        """This instance's SDK client — built once, reused (``LoopBoundClient``)."""
        return self._clients.get()

    async def aclose(self) -> None:
        """Close the cached SDK client (a host calls it at shutdown)."""
        await self._clients.aclose()

    def _new_client(self):
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                'anthropic not installed. Run: pip install "cogno-anima[anthropic]"'
            ) from exc
        return anthropic.AsyncAnthropic(api_key=self.api_key, timeout=self.timeout,
                                        max_retries=SDK_MAX_RETRIES)  # the ONE retry layer is the host's

    async def generate(self, system: str, prompt: str) -> tuple[str, int, int]:
        client = self._client()
        kwargs: dict = {
            "model": self.model, "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        log_request(logger, "anthropic", self.model, system, prompt)
        try:
            t0 = time.perf_counter()
            resp = await client.messages.create(**kwargs)
            # First TEXT block, not content[0]: extended-thinking models emit a leading
            # ``thinking`` block, so indexing [0] would AttributeError on the answer.
            text = next((b.text for b in (resp.content or [])
                         if getattr(b, "type", None) == "text"), "")
            usage = resp.usage
            tokens_in = usage.input_tokens if usage else 0
            tokens_out = usage.output_tokens if usage else 0
            log_done(logger, "anthropic", self.model, t0, tokens_in, tokens_out)
            return text, tokens_in, tokens_out
        except Exception as exc:
            if _is_auth_error(exc):
                raise InvalidAPIKeyError(
                    f"ANTHROPIC_API_KEY invalid/rejected (model={self.model}): {error_label(exc)}"
                ) from None
            warn_if_retryable(logger, "anthropic", self.model, exc)
            raise

    async def chat_with_tools(self, messages, tools, tool_choice=None):
        client = self._client()
        anthropic_tools = [
            {"name": t.get("function", {}).get("name", ""),
             "description": t.get("function", {}).get("description", ""),
             "input_schema": t.get("function", {}).get("parameters", {"type": "object", "properties": {}})}
            for t in tools
        ]
        system_text, conv = self._convert_messages(messages)
        kwargs: dict = {"model": self.model, "messages": conv,
                        "tools": anthropic_tools, "max_tokens": self.max_tokens}
        if tool_choice == "required":
            kwargs["tool_choice"] = {"type": "any"}
        elif isinstance(tool_choice, dict):
            kwargs["tool_choice"] = tool_choice
        if system_text:
            kwargs["system"] = system_text
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        try:
            resp = await client.messages.create(**kwargs)
            usage = resp.usage
            result: dict = {"content": ""}
            tool_calls = []
            for block in resp.content:
                if block.type == "text":
                    result["content"] += block.text
                elif block.type == "tool_use":
                    tool_calls.append({
                        "id": block.id, "type": "function",
                        "function": {"name": block.name,
                                     "arguments": json.dumps(block.input)
                                     if isinstance(block.input, dict) else str(block.input)},
                    })
            if tool_calls:
                result["tool_calls"] = tool_calls
            elif result["content"]:
                rescued = parse_tool_calls_from_text(result["content"], tools)
                if rescued:
                    result["tool_calls"] = rescued
            return result, usage.input_tokens if usage else 0, usage.output_tokens if usage else 0
        except Exception as exc:
            if _is_auth_error(exc):
                raise InvalidAPIKeyError(
                    f"ANTHROPIC_API_KEY invalid/rejected (model={self.model}): {error_label(exc)}"
                ) from None
            raise

    @staticmethod
    def _convert_messages(messages: list[dict]) -> tuple[str, list[dict]]:
        """OpenAI-format messages → (system_text, anthropic_messages)."""
        system_text = system_text_of(messages, takes_parts=True)
        out: list[dict] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                continue                      # in ``system_text``
            elif role == "tool":
                block = {"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""),
                         "content": msg.get("content", "")}
                # Coalesce consecutive tool results into ONE user message: parallel tool_calls
                # feed back as multiple `tool` messages, and Anthropic rejects consecutive
                # same-role turns (400) — they must share a single user turn's content list.
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif role == "assistant" and msg.get("tool_calls"):
                blocks = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    args = func.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    blocks.append({"type": "tool_use", "id": tc.get("id", ""),
                                   "name": func.get("name", ""), "input": args})
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": role, "content": msg.get("content", "")})
        return system_text, out

    def schema_dialect(self, form: str) -> None:
        """No schema travels with this provider's ``generate``: ``None`` for every form.

        The method answers; its absence would say nothing. There is deliberately NO
        ``generate_structured`` beside it, so this class does not satisfy ``StructuredBackend``
        and a stage calls ``generate`` exactly as it always did.
        """
        return None

    def supports_native_tools(self) -> bool:
        return True

