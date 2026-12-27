"""Unit tests for the Anthropic / Groq / Gemini / Bedrock backends.

All SDKs are mocked (no network, SDKs not required): clients are monkeypatched
in, auth errors are simulated with the attributes/exception names the backends'
``_is_auth_error`` helpers look for, and Gemini's inline-imported SDK is injected
into ``sys.modules``. Covers generate + chat_with_tools (native tool_calls and
the text-rescue branch) + message conversion + error contract.
"""

import hashlib
import json
import sys
import types as pytypes

import pytest

from cogno_synapse import AnthropicBackend, GroqBackend, GeminiBackend, BedrockBackend, OpenAIBackend
from cogno_synapse.errors import InvalidAPIKeyError


class _Box:
    """Generic attribute bag for faking SDK response objects."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ════════════════════════ Anthropic ════════════════════════

class _AnthropicMessages:
    def __init__(self, fn):
        self._fn = fn

    async def create(self, **kw):
        return self._fn(**kw)


class FakeAnthropicClient:
    def __init__(self, fn):
        self.messages = _AnthropicMessages(fn)

    async def close(self):
        pass


def _anthropic_resp(text="hi", tool_uses=None, ti=5, to=3):
    blocks = []
    if text:
        blocks.append(_Box(type="text", text=text))
    for tu in tool_uses or []:
        blocks.append(_Box(type="tool_use", id=tu["id"], name=tu["name"], input=tu["input"]))
    return _Box(content=blocks, usage=_Box(input_tokens=ti, output_tokens=to))


@pytest.mark.asyncio
async def test_anthropic_generate(monkeypatch):
    b = AnthropicBackend(model="claude-3-haiku", api_key="k", temperature=0.0)
    monkeypatch.setattr(b, "_client", lambda: FakeAnthropicClient(lambda **kw: _anthropic_resp("hello")))
    assert await b.generate("sys", "p") == ("hello", 5, 3)


@pytest.mark.asyncio
async def test_anthropic_chat_with_tools_native(monkeypatch):
    b = AnthropicBackend(model="claude-3-haiku", api_key="k")
    resp = _anthropic_resp(text="", tool_uses=[{"id": "tu1", "name": "get_balance", "input": {"x": 1}}])
    monkeypatch.setattr(b, "_client", lambda: FakeAnthropicClient(lambda **kw: resp))
    msg, ti, to = await b.chat_with_tools(
        [{"role": "user", "content": "x"}],
        [{"function": {"name": "get_balance", "parameters": {}}}], tool_choice="required")
    assert msg["tool_calls"][0]["function"]["name"] == "get_balance"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"x": 1}


@pytest.mark.asyncio
async def test_anthropic_chat_with_tools_text_rescue(monkeypatch):
    b = AnthropicBackend(model="claude-3-haiku", api_key="k")
    leak = '<TOOL_CALL>{"tool": "get_balance", "args": {}}</TOOL_CALL>'
    monkeypatch.setattr(b, "_client", lambda: FakeAnthropicClient(lambda **kw: _anthropic_resp(leak)))
    msg, _, _ = await b.chat_with_tools(
        [{"role": "user", "content": "x"}], [{"function": {"name": "get_balance"}}])
    assert msg["tool_calls"][0]["function"]["name"] == "get_balance"


@pytest.mark.asyncio
async def test_anthropic_auth_error(monkeypatch):
    def boom(**kw):
        raise type("AuthErr", (Exception,), {"status_code": 401})("nope")
    b = AnthropicBackend(model="m", api_key="bad")
    monkeypatch.setattr(b, "_client", lambda: FakeAnthropicClient(boom))
    with pytest.raises(InvalidAPIKeyError):
        await b.generate("s", "p")


@pytest.mark.asyncio
async def test_anthropic_generic_error_propagates(monkeypatch):
    def boom(**kw):
        raise ValueError("transient")
    b = AnthropicBackend(model="m", api_key="k")
    monkeypatch.setattr(b, "_client", lambda: FakeAnthropicClient(boom))
    with pytest.raises(ValueError):
        await b.generate("s", "p")


def test_anthropic_convert_messages():
    _, conv = AnthropicBackend._convert_messages([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "t1", "function": {"name": "f", "arguments": '{"a": 1}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "42"},
    ])
    assert conv[0] == {"role": "user", "content": "hi"}
    assert conv[1]["content"][1]["type"] == "tool_use"          # assistant tool_use block
    assert conv[2]["content"][0]["type"] == "tool_result"       # tool result as user block


# ════════════════════════ Groq (OpenAI-shaped) ════════════════════════

class _GroqCompletions:
    def __init__(self, fn):
        self._fn = fn

    async def create(self, **kw):
        return self._fn(**kw)


class FakeGroqClient:
    def __init__(self, fn):
        self.chat = _Box(completions=_GroqCompletions(fn))

    async def close(self):
        pass


def _openai_shaped(content="hi", tool_calls=None, ti=8, to=4):
    tcs = []
    for tc in tool_calls or []:
        fn = _Box(name=tc["name"], arguments=json.dumps(tc["args"]))
        tcs.append(_Box(id=tc.get("id", "c1"), function=fn))
    msg = _Box(content=content, tool_calls=tcs or None)
    return _Box(choices=[_Box(message=msg)], usage=_Box(prompt_tokens=ti, completion_tokens=to))


@pytest.mark.asyncio
async def test_groq_generate(monkeypatch):
    b = GroqBackend(model="llama-3.1-8b-instant", api_key="k", temperature=0.0)
    monkeypatch.setattr(b, "_client", lambda: FakeGroqClient(lambda **kw: _openai_shaped("hello")))
    assert await b.generate("sys", "p") == ("hello", 8, 4)


@pytest.mark.asyncio
async def test_groq_chat_with_tools_native(monkeypatch):
    b = GroqBackend(model="m", api_key="k")
    monkeypatch.setattr(b, "_client", lambda: FakeGroqClient(
        lambda **kw: _openai_shaped("", tool_calls=[{"name": "add", "args": {"n": 2}}])))
    msg, _, _ = await b.chat_with_tools([{"role": "user", "content": "x"}],
                                        [{"function": {"name": "add"}}], tool_choice="auto")
    assert msg["tool_calls"][0]["function"]["name"] == "add"


@pytest.mark.asyncio
async def test_groq_chat_with_tools_text_rescue(monkeypatch):
    b = GroqBackend(model="m", api_key="k")
    leak = '[get_balance]'
    monkeypatch.setattr(b, "_client", lambda: FakeGroqClient(lambda **kw: _openai_shaped(leak)))
    msg, _, _ = await b.chat_with_tools([{"role": "user", "content": "x"}],
                                        [{"function": {"name": "get_balance"}}])
    assert msg["tool_calls"][0]["function"]["name"] == "get_balance"


@pytest.mark.asyncio
async def test_groq_auth_error(monkeypatch):
    def boom(**kw):
        raise type("AuthenticationError", (Exception,), {})("bad key")
    b = GroqBackend(model="m", api_key="bad")
    monkeypatch.setattr(b, "_client", lambda: FakeGroqClient(boom))
    with pytest.raises(InvalidAPIKeyError):
        await b.generate("s", "p")


# ════════════════════════ Bedrock (Converse API) ════════════════════════

class FakeBedrockClient:
    def __init__(self, fn):
        self._fn = fn

    def converse(self, **kw):
        return self._fn(**kw)


def _bedrock_resp(text="hi", tool_uses=None, ti=6, to=2):
    content = []
    if text:
        content.append({"text": text})
    for tu in tool_uses or []:
        content.append({"toolUse": {"toolUseId": tu["id"], "name": tu["name"], "input": tu["input"]}})
    return {"output": {"message": {"content": content}},
            "usage": {"inputTokens": ti, "outputTokens": to}}


@pytest.mark.asyncio
async def test_bedrock_generate(monkeypatch):
    b = BedrockBackend(model="anthropic.claude-3", temperature=0.0)
    b._client = FakeBedrockClient(lambda **kw: _bedrock_resp("hello"))
    assert await b.generate("sys", "p") == ("hello", 6, 2)


@pytest.mark.asyncio
async def test_bedrock_chat_with_tools_native(monkeypatch):
    b = BedrockBackend(model="anthropic.claude-3")
    b._client = FakeBedrockClient(
        lambda **kw: _bedrock_resp("", tool_uses=[{"id": "u1", "name": "book", "input": {"d": "fri"}}]))
    msg, ti, to = await b.chat_with_tools([{"role": "user", "content": "x"}],
                                          [{"function": {"name": "book", "parameters": {}}}],
                                          tool_choice="required")
    assert msg["tool_calls"][0]["function"]["name"] == "book"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"d": "fri"}


@pytest.mark.asyncio
async def test_bedrock_chat_with_tools_text_rescue(monkeypatch):
    b = BedrockBackend(model="anthropic.claude-3")
    leak = '{"tool": "book", "args": {"d": "fri"}}'
    b._client = FakeBedrockClient(lambda **kw: _bedrock_resp(leak))
    msg, _, _ = await b.chat_with_tools([{"role": "user", "content": "x"}],
                                        [{"function": {"name": "book"}}])
    assert msg["tool_calls"][0]["function"]["name"] == "book"


@pytest.mark.asyncio
async def test_bedrock_generic_error_propagates(monkeypatch):
    def boom(**kw):
        raise RuntimeError("throttled")
    b = BedrockBackend(model="m")
    b._client = FakeBedrockClient(boom)
    with pytest.raises(RuntimeError):
        await b.generate("s", "p")


@pytest.mark.asyncio
async def test_bedrock_auth_error_with_fake_botocore(monkeypatch):
    # Inject a minimal botocore so _is_auth_error can recognise a ClientError.
    fake_botocore = pytypes.ModuleType("botocore")
    fake_exc = pytypes.ModuleType("botocore.exceptions")

    class ClientError(Exception):
        def __init__(self, response):
            self.response = response
            super().__init__("client error")

    class NoCredentialsError(Exception):
        pass

    fake_exc.ClientError = ClientError
    fake_exc.NoCredentialsError = NoCredentialsError
    fake_botocore.exceptions = fake_exc
    monkeypatch.setitem(sys.modules, "botocore", fake_botocore)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", fake_exc)

    def boom(**kw):
        raise ClientError({"Error": {"Code": "AccessDeniedException"}})
    b = BedrockBackend(model="m")
    b._client = FakeBedrockClient(boom)
    with pytest.raises(InvalidAPIKeyError):
        await b.generate("s", "p")


def test_bedrock_convert_messages():
    _, conv = BedrockBackend._convert_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "function": {"name": "f", "arguments": '{"a": 1}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "42"},
    ])
    assert conv[0]["content"][0]["text"] == "hi"
    assert conv[1]["content"][0]["toolUse"]["name"] == "f"
    assert conv[2]["content"][0]["toolResult"]["toolUseId"] == "t1"


# ════════════════════════ Gemini (google-genai injected) ════════════════════════

class _GeminiModels:
    def __init__(self, fn):
        self._fn = fn

    async def generate_content(self, **kw):
        return self._fn(**kw)


class FakeGeminiClient:
    def __init__(self, fn):
        self.aio = _Box(models=_GeminiModels(fn))


def _gemini_resp(text="hi", func_calls=None, ti=4, to=2):
    parts = []
    if text:
        parts.append(_Box(text=text, function_call=None))
    for fc in func_calls or []:
        parts.append(_Box(text=None, function_call=_Box(name=fc["name"], args=fc["args"])))
    candidate = _Box(content=_Box(parts=parts))
    return _Box(text=text, candidates=[candidate],
                usage_metadata=_Box(prompt_token_count=ti, candidates_token_count=to))


@pytest.mark.asyncio
async def test_gemini_generate(monkeypatch):
    b = GeminiBackend(model="gemini-2.0-flash", api_key="k", temperature=0.0)
    monkeypatch.setattr(b, "_client", lambda: FakeGeminiClient(lambda **kw: _gemini_resp("hello")))
    assert await b.generate("sys", "p") == ("hello", 4, 2)


@pytest.mark.asyncio
async def test_gemini_auth_error_by_message(monkeypatch):
    def boom(**kw):
        raise ValueError("API key not valid. Please pass a valid API key.")
    b = GeminiBackend(model="m", api_key="bad")
    monkeypatch.setattr(b, "_client", lambda: FakeGeminiClient(boom))
    with pytest.raises(InvalidAPIKeyError):
        await b.generate("s", "p")


def _inject_fake_genai(monkeypatch, response):
    """Inject google.genai + google.genai.types so chat_with_tools imports them."""
    fake_types = pytypes.ModuleType("google.genai.types")
    for name in ("FunctionDeclaration", "Tool", "Content", "Part", "FunctionCall",
                 "FunctionResponse", "ToolConfig", "FunctionCallingConfig",
                 "GenerateContentConfig"):
        setattr(fake_types, name, _Box)
    fake_genai = pytypes.ModuleType("google.genai")
    fake_genai.types = fake_types
    fake_genai.Client = lambda **kw: FakeGeminiClient(lambda **kw2: response)
    fake_google = pytypes.ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)


@pytest.mark.asyncio
async def test_gemini_chat_with_tools_native(monkeypatch):
    resp = _gemini_resp(text="", func_calls=[{"name": "get_balance", "args": {"k": "v"}}])
    _inject_fake_genai(monkeypatch, resp)
    b = GeminiBackend(model="gemini-2.0-flash", api_key="k")
    msg, ti, to = await b.chat_with_tools([{"role": "system", "content": "s"},
                                           {"role": "user", "content": "x"}],
                                          [{"function": {"name": "get_balance", "parameters": {}}}],
                                          tool_choice="required")
    assert msg["tool_calls"][0]["function"]["name"] == "get_balance"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"k": "v"}


def test_gemini_convert_messages():
    fake_types = pytypes.ModuleType("t")
    for name in ("Content", "Part", "FunctionCall", "FunctionResponse"):
        setattr(fake_types, name, _Box)
    system_text, contents = GeminiBackend._convert_messages([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "function": {"name": "f", "arguments": '{"a": 1}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "42"},
    ], fake_types)
    assert system_text == "be brief"
    assert len(contents) == 4


# ════════════════════════ shared: supports_native_tools ════════════════════════

def test_all_providers_support_native_tools():
    assert AnthropicBackend(model="m", api_key="k").supports_native_tools() is True
    assert GroqBackend(model="m", api_key="k").supports_native_tools() is True
    assert GeminiBackend(model="m", api_key="k").supports_native_tools() is True
    assert BedrockBackend(model="m").supports_native_tools() is True


# ════════════════ production-readiness sweep regressions ════════════════

@pytest.mark.asyncio
async def test_anthropic_generate_skips_leading_thinking_block(monkeypatch):
    # extended-thinking models emit a `thinking` block before the text → content[0] would crash
    b = AnthropicBackend(model="m", api_key="k")
    resp = _Box(content=[_Box(type="thinking", text=None), _Box(type="text", text="answer")],
                usage=_Box(input_tokens=1, output_tokens=1))
    monkeypatch.setattr(b, "_client", lambda: FakeAnthropicClient(lambda **kw: resp))
    assert (await b.generate("s", "p"))[0] == "answer"


def test_anthropic_convert_coalesces_parallel_tool_results():
    # parallel tool_calls feed back as consecutive `tool` messages; Anthropic rejects consecutive
    # same-role turns → they must share ONE user message's content list.
    _, conv = AnthropicBackend._convert_messages([
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "function": {"name": "a", "arguments": "{}"}},
            {"id": "t2", "function": {"name": "b", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "r1"},
        {"role": "tool", "tool_call_id": "t2", "content": "r2"},
    ])
    users = [m for m in conv if m["role"] == "user"]
    assert len(users) == 1
    assert [blk["tool_use_id"] for blk in users[0]["content"]] == ["t1", "t2"]


def test_bedrock_convert_coalesces_parallel_tool_results():
    _, conv = BedrockBackend._convert_messages([
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "function": {"name": "a", "arguments": "{}"}},
            {"id": "t2", "function": {"name": "b", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "r1"},
        {"role": "tool", "tool_call_id": "t2", "content": "r2"},
    ])
    users = [m for m in conv if m["role"] == "user"]
    assert len(users) == 1
    assert [blk["toolResult"]["toolUseId"] for blk in users[0]["content"]] == ["t1", "t2"]


def test_gemini_tool_result_carries_originating_function_name():
    # Gemini correlates a FunctionResponse to its call BY NAME — a constant "tool_result" breaks
    # multi-turn grounding. The tool result must echo the originating call's function name.
    class _FakeTypes:
        Content = staticmethod(lambda **kw: _Box(**kw))
        Part = staticmethod(lambda **kw: _Box(**kw))
        FunctionResponse = staticmethod(lambda **kw: _Box(**kw))
        FunctionCall = staticmethod(lambda **kw: _Box(**kw))
    _, contents = GeminiBackend._convert_messages([
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "function": {"name": "get_balance", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
    ], _FakeTypes)
    fr = contents[-1].parts[0].function_response
    assert fr.name == "get_balance"      # not the constant "tool_result"


def test_gemini_nested_tool_args_serialize_without_error():
    # dict(fc.args) only shallow-converts proto MapComposite; the default= hook must deep-convert
    # nested containers so json.dumps doesn't raise TypeError.
    import json as _json

    from cogno_synapse.gemini_backend import _proto_to_plain

    class _Composite:
        """A proto-MapComposite stand-in: a mapping json.dumps CANNOT serialize on its own."""
        def __init__(self, d):
            self._d = dict(d)
        def keys(self):
            return self._d.keys()
        def __getitem__(self, k):
            return self._d[k]
        def items(self):
            return self._d.items()

    nested = _Composite({"slot": _Composite({"day": "fri"})})
    dumped = _json.dumps(dict(nested), default=_proto_to_plain)   # mirrors the backend call
    assert _json.loads(dumped) == {"slot": {"day": "fri"}}


# ════════════════ every system message of the list reaches the model ════════════════
#
# Anthropic, Bedrock and Gemini take the system text outside the conversation, and a list may carry
# several system messages: who the assistant is at the top and, after the user's message, a note
# about a call that already ran. Each adapter used to send the last one only.

TAKE_ONE_SYSTEM_TEXT = ("anthropic", "bedrock", "gemini")
PERSONA = "You are the front desk of a sailing school.\n\nAnswer in one paragraph.\n"
NOTE = "[ALREADY DONE] book_lesson\nThe lesson is booked for Friday."
CONVERSATION = [
    {"role": "user", "content": "Book Friday, and Monday too."},
    {"role": "assistant", "content": "One moment.", "tool_calls": [
        {"id": "t1", "function": {"name": "book_lesson", "arguments": '{"day": "friday"}'}},
        {"id": "t2", "function": {"name": "book_lesson", "arguments": '{"day": "monday"}'}}]},
    {"role": "tool", "tool_call_id": "t1", "content": "booked"},
    {"role": "tool", "tool_call_id": "t2", "content": "no place left"},
    {"role": "assistant", "content": "Friday is booked, Monday is full."},
    {"role": "user", "content": "Thank you."},
]
BOOK_LESSON = [{"type": "function", "function": {
    "name": "book_lesson", "description": "Books a lesson.",
    "parameters": {"type": "object", "properties": {"day": {"type": "string"}}}}}]


def _system(content):
    return {"role": "system", "content": content}


def _plain(value):
    """A request as plain data: Gemini's types are attribute bags here."""
    if isinstance(value, _Box):
        value = vars(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return [_plain(item) for item in value] if isinstance(value, (list, tuple)) else value


def _listening(provider, monkeypatch):
    """``(backend, seen)``: a backend whose client keeps every request it is given in ``seen``."""
    seen: list = []

    def client(kind, response):
        return kind(lambda **request: seen.append(_plain(request)) or response)

    if provider == "bedrock":
        backend = BedrockBackend(model="m")
        backend._client = client(FakeBedrockClient, _bedrock_resp())
        return backend, seen
    if provider == "gemini":
        _inject_fake_genai(monkeypatch, None)
    cls, fake = {
        "anthropic": (AnthropicBackend, client(FakeAnthropicClient, _anthropic_resp())),
        "gemini": (GeminiBackend, client(FakeGeminiClient, _gemini_resp())),
        "groq": (GroqBackend, client(FakeGroqClient, _openai_shaped())),
        "openai": (OpenAIBackend, client(FakeGroqClient, _openai_shaped())),
    }[provider]
    backend = cls(model="m", api_key="k")
    monkeypatch.setattr(backend, "_client", lambda: fake)
    return backend, seen


def _system_received(provider, request):
    """The system text of a request, read where each provider reads it."""
    if provider == "gemini":
        return request["config"].get("system_instruction")
    if provider == "bedrock":
        (block,) = request["system"]
        assert list(block) == ["text"]
        return block["text"]
    return request.get("system")


def _convert(provider, messages):
    """``(system text, conversation)`` as ``provider``'s adapter converts ``messages``."""
    if provider == "gemini":
        types = pytypes.SimpleNamespace(Content=_Box, Part=_Box, FunctionCall=_Box, FunctionResponse=_Box)
        return tuple(_plain(GeminiBackend._convert_messages(messages, types)))
    cls = {"anthropic": AnthropicBackend, "bedrock": BedrockBackend}[provider]
    return tuple(_plain(cls._convert_messages(messages)))


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
async def test_the_model_receives_the_persona_and_the_note(provider, monkeypatch):
    """On the turn that confirms a write the note took the persona's place, and the model answered
    without knowing who it was."""
    backend, seen = _listening(provider, monkeypatch)
    await backend.chat_with_tools(
        [_system(PERSONA), {"role": "user", "content": "yes"}, _system(NOTE)], BOOK_LESSON)
    assert _system_received(provider, seen[0]) == f"{PERSONA}\n\n{NOTE}"


@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
def test_system_messages_go_in_the_order_they_came(provider):
    messages = [_system("one"), CONVERSATION[0], _system("two"), *CONVERSATION[1:], _system("three")]
    system, _ = _convert(provider, messages)
    assert system == "one\n\ntwo\n\nthree"


@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
def test_a_text_cut_at_a_blank_line_is_the_same_request(provider):
    """So a caller may send the part that never changes in a message of its own, first."""
    whole = _convert(provider, [_system(f"{PERSONA}\n\n{NOTE}"), *CONVERSATION])
    assert _convert(provider, [_system(PERSONA), _system(NOTE), *CONVERSATION]) == whole


#: SHA-256 of the whole request for ONE system message, taken on the tree before this section existed.
#: Take it again only when a request changes on purpose.
REQUEST_BEFORE = {
    "anthropic": "72e7b511b2c77a1c9b79ec3150dacf330099404a7edfc8a7efc8fd94fa4689eb",
    "bedrock": "f1ec6713e1b0ba3e33e05b0fbd813c19c8591023a9a899ce002ab90e1b22d2ef",
    "gemini": "cc047a59e8e04927062a8367eb19889413b888a9d953bfe6bcf5e9e3b23b4a0f",
    "groq": "36a919ba156c47cc64f977324cf3f06999d29ae8e31571583a3c6dcfddd427ed",
    "openai": "6676b10a2b608e9fb7fa7e64695fe5fe6be0eff8262e8cf4ae1eddba66d61fbc",
}


def _digest(request):
    return hashlib.sha256(json.dumps(request, ensure_ascii=False).encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", sorted(REQUEST_BEFORE))
async def test_one_system_message_is_the_request_it_was(provider, monkeypatch):
    backend, seen = _listening(provider, monkeypatch)
    for text in (PERSONA, PERSONA + " "):
        await backend.chat_with_tools([_system(text), *CONVERSATION], BOOK_LESSON, "required")
    same, one_space_more = map(_digest, seen)
    assert same == REQUEST_BEFORE[provider]
    assert one_space_more != same                 # the control: the digest sees one byte


@pytest.mark.parametrize("text", [PERSONA, "\n\n  indented", "ends in a blank line\n\n", "  \n"])
@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
def test_a_system_message_alone_goes_as_it_was_written(provider, text):
    assert _convert(provider, [_system(text), *CONVERSATION])[0] == text


@pytest.mark.parametrize("nothing", ["", "  \n", None, [], [{"type": "text", "text": ""}]])
@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
def test_a_system_message_that_says_nothing_changes_nothing(provider, nothing):
    alone = _convert(provider, [_system(PERSONA), *CONVERSATION])
    assert _convert(provider, [_system(PERSONA), *CONVERSATION, _system(nothing)]) == alone
    assert _convert(provider, [_system(nothing), _system(PERSONA), *CONVERSATION]) == alone


@pytest.mark.parametrize("nothing", ["", None, []])
@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
def test_no_system_text_is_an_empty_string(provider, nothing):
    assert _convert(provider, [_system(nothing), *CONVERSATION])[0] == ""
    assert _convert(provider, CONVERSATION)[0] == ""


IN_PARTS = [{"type": "text", "text": "one", "cache_control": {"type": "ephemeral"}},
            {"type": "image_url", "image_url": {"url": "a.png"}}, {"type": "text", "text": "two"}]


@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
def test_a_content_in_parts_gives_the_text_of_each_part(provider):
    system, _ = _convert(provider, [_system(IN_PARTS), CONVERSATION[0], _system(NOTE)])
    assert system == f"one\n\ntwo\n\n{NOTE}"


@pytest.mark.parametrize("provider, received", [
    ("anthropic", IN_PARTS),       # its own shape for a system text: the cache marker stays in its place
    ("bedrock", "one\n\ntwo"),     # these two take the text of a string only
    ("gemini", "one\n\ntwo"),
])
def test_one_system_message_in_parts(provider, received):
    assert _convert(provider, [_system(IN_PARTS), *CONVERSATION])[0] == received


@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
def test_a_system_message_stays_out_of_the_conversation(provider):
    """Wherever it stands, between two results of one round too."""
    _, conversation = _convert(provider, CONVERSATION)
    for at in range(len(CONVERSATION) + 1):
        messages = [*CONVERSATION[:at], _system(NOTE), *CONVERSATION[at:]]
        assert _convert(provider, messages) == (NOTE, conversation)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["groq", "openai"])
async def test_a_provider_that_takes_the_list_gets_every_message_in_its_place(provider, monkeypatch):
    backend, seen = _listening(provider, monkeypatch)
    messages = [_system(PERSONA), {"role": "user", "content": "yes"}, _system(NOTE)]
    await backend.chat_with_tools(messages, BOOK_LESSON)
    assert seen[0]["messages"] == [_system(PERSONA), {"role": "user", "content": "yes"}, _system(NOTE)]


@pytest.mark.parametrize("provider", TAKE_ONE_SYSTEM_TEXT)
def test_every_system_message_counts_whatever_it_looks_like(provider):
    """Two equal notes are two calls that ran. Parts may be a tuple, and bare strings."""
    assert _convert(provider, [_system(NOTE), _system(NOTE)])[0] == f"{NOTE}\n\n{NOTE}"
    in_parts = _system(({"text": "one"}, "two"))
    assert _convert(provider, [in_parts, _system("three")])[0] == "one\n\ntwo\n\nthree"
    assert _convert(provider, [_system(PERSONA), {"role": "system"}])[0] == PERSONA


@pytest.mark.parametrize("nothing", ["", "  \n", None, []])
def test_a_blank_note_leaves_the_cache_markers_where_they_are(nothing):
    assert _convert("anthropic", [_system(IN_PARTS), *CONVERSATION, _system(nothing)])[0] == IN_PARTS
