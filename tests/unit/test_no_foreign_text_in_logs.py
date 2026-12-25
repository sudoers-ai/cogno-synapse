"""No log line, and no error this package raises, carries the text of somebody else's exception.

A provider writes the text of its own errors, and an HTTP client the text of its own: either can
quote the key that was refused, a header, the URL or the request. So a line names the exception's
CLASS, and its status where there is one. Never ``str``, ``repr``, ``args`` or the object itself: a
structured handler may serialise a record's arguments on its own.

Two halves, because neither is enough alone:

* **the source half** parses every module of the package and refuses a log call, or the building of
  an error, that reads a caught exception for more than its class or its status. It has no
  allow-list: a line that would need one is a line to write differently;
* **the behaviour half** makes a fake provider raise an error whose text holds a made-up key, one
  case per line, and looks for the key in everything a handler can print: the line, its arguments,
  the raised message and its traceback. Each case must PRODUCE what it is for: an absence over a
  line that never ran proves nothing.
"""

from __future__ import annotations

import ast
import logging
import sys
import textwrap
import traceback
import types as pytypes
from pathlib import Path

import pytest

import cogno_synapse
from cogno_synapse import (
    AnthropicBackend,
    BedrockBackend,
    GeminiBackend,
    GroqBackend,
    InvalidAPIKeyError,
    OllamaBackend,
    OpenAIBackend,
    OpenAIEmbedder,
    no_credit_refusal,
)
from cogno_synapse import _obs, bedrock_backend

PKG = Path(cogno_synapse.__file__).parent

# ── the source half ───────────────────────────────────────────────────────────────────────────

_LEVELS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "fatal", "log"}
#: What may be read of a caught exception: its class, a test on it, its status, and the labels made
#: of those (which :func:`test_a_label_is_a_class_and_a_closed_code` holds to it).
_SAFE_CALLS = {"type", "isinstance", "status_of", "error_label", "_refusal_label"}
#: Parameters that hold an exception by name, when no annotation says so.
_EXCEPTION_PARAMETERS = {"exc", "err", "error", "exception"}
_Function = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_Binding = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor,
            ast.comprehension)


def _called(node: ast.AST) -> str:
    """The last name of what a call calls: ``warning`` for ``log.warning(...)``."""
    func = getattr(node, "func", None)
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _reads(node: ast.AST, tainted: "set[str]") -> bool:
    """Does ``node`` read a caught exception for more than its class or its status?"""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_CALLS:
            return False
        name = _called(node)
        if name in ("format_exc", "exc_info") or (name == "exception" and not node.args):
            return True                       # traceback.format_exc(), sys.exc_info(), task.exception()
    if isinstance(node, (ast.Name, ast.Attribute)) and ast.unparse(node) in tainted:
        return True
    return any(_reads(child, tainted) for child in ast.iter_child_nodes(node))


def _bound(target: "ast.AST | None") -> "set[str]":
    """The names an assignment to ``target`` writes: ``self.last`` is one, ``self`` is not."""
    if isinstance(target, (ast.Name, ast.Attribute)):
        return {ast.unparse(target)}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_bound(t) for t in target.elts))
    return _bound(getattr(target, "value", None)) if target is not None else set()


def _tainted(scope: "list[ast.AST]") -> "set[str]":
    """The names of ``scope`` that hold an exception, or something made out of one."""
    nodes = [node for top in scope for node in ast.walk(top)]
    found = {n.name for n in nodes if isinstance(n, ast.ExceptHandler) and n.name}
    for node in nodes:
        if isinstance(node, _Function):
            for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                said = ast.unparse(arg.annotation) if arg.annotation else ""
                if arg.arg in _EXCEPTION_PARAMETERS or "Exception" in said or "Error" in said:
                    found.add(arg.arg)
    while True:                               # an assignment carries it on, so read until it settles
        before = len(found)
        for node in nodes:
            if isinstance(node, _Binding):
                value = getattr(node, "iter", None) or getattr(node, "value", None)
                if value is not None and _reads(value, found):
                    targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
                    found |= set().union(*(_bound(t) for t in targets))
        if len(found) == before:
            return found


def _is_sink(node: ast.AST) -> bool:
    """A log call, a ``print`` or a ``warnings.warn``, or the building of an error to raise."""
    if not isinstance(node, ast.Call):
        return False
    name = _called(node)
    if name == "with_traceback":
        return False                          # the same exception, going on
    if isinstance(node.func, ast.Attribute) and name in _LEVELS and node.args:
        return True
    return name == "print" or name.endswith(("Error", "Exception"))


def _offences(source: str) -> "list[str]":
    """``line: text`` of every sink of ``source`` that carries an exception's text."""
    tree = ast.parse(source)
    functions = [n for n in ast.walk(tree) if isinstance(n, _Function)]
    outside = [n for n in tree.body if not isinstance(n, (*_Function, ast.ClassDef))]
    out: "dict[int, str]" = {}
    for scope in [*([f] for f in functions), outside]:
        names = _tainted(scope)
        nodes = [node for top in scope for node in ast.walk(top)]
        raised = {id(n.exc) for n in nodes if isinstance(n, ast.Raise)}
        for node in nodes:
            if not (_is_sink(node) or (id(node) in raised and isinstance(node, ast.Call)
                                       and _called(node) != "with_traceback")):
                continue
            assert isinstance(node, ast.Call)
            traced = _called(node) == "exception" or any(
                k.arg in ("exc_info", "stack_info")
                and not (isinstance(k.value, ast.Constant) and not k.value.value)
                for k in node.keywords)
            if traced or any(_reads(a, names) for a in [*node.args, *node.keywords]):
                out[node.lineno] = f"{node.lineno}: {' '.join(ast.unparse(node).split())}"
    return [out[line] for line in sorted(out)]


def _modules() -> "list[Path]":
    return sorted(PKG.rglob("*.py"))


def test_no_module_writes_an_exceptions_text():
    found = [f"{path.relative_to(PKG)}:{line}" for path in _modules()
             for line in _offences(path.read_text(encoding="utf-8"))]
    assert found == [], "name the exception's class (type(exc).__name__), never its text"


def test_the_reader_reads_the_package():
    """Control: a reader that found no module, or no log call, would pass over anything."""
    nodes = [n for path in _modules() for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))]
    assert sum(_is_sink(n) for n in nodes) >= 40
    assert sum(isinstance(n, ast.ExceptHandler) and bool(n.name) for n in nodes) >= 10


@pytest.mark.parametrize("line", [
    'log.warning("event=x error=%s", exc)',
    'log.warning("event=x error=%s", str(exc))',
    'log.warning("event=x error=%r", exc.args)',
    'log.warning(f"event=x error={exc}")',
    'log.warning("event=x error=" + repr(exc))',
    'log.warning("event=x", extra={"error": exc})',
    'log.warning("event=x", exc_info=True)',
    'log.exception("event=x")',
    'self._log.error("event=x body=%s", exc.response.text)',
    'text = str(exc)[:80]; log.info("event=x error=%s", text)',
    'log.info("event=x error=%s", traceback.format_exc())',
    'self.last = exc; log.info("event=x error=%s", self.last)',
    'print(exc)',
    'raise ValueError(f"refused: {exc}")',
    'raise Refused("refused", exc) from exc',
    'failure = ValueError(str(exc)); raise failure',
])
def test_the_reader_sees_a_planted_line(line):
    source = "try:\n    work()\nexcept Exception as exc:\n" + textwrap.indent(
        line.replace("; ", "\n"), "    ")
    assert len(_offences(source)) == 1, line
    inside = "def f(self):\n" + textwrap.indent(source, "    ")
    assert len(_offences(inside)) == 1, line


def test_the_reader_sees_an_exception_that_arrived_as_an_argument():
    assert _offences("def warn(log, failure: Exception):\n    log.info('event=x %s', failure)")
    assert _offences("def warn(log, exc):\n    log.info('event=x %s', exc)")


@pytest.mark.parametrize("line", [
    'log.warning("event=x error=%s", type(exc).__name__)',
    'log.warning("event=x status=%s error=%s", status_of(exc), type(exc).__name__)',
    'raise Refused(f"refused: {error_label(exc)}") from None',
    'log.warning("event=x left=%s", isinstance(exc, OSError))',
    'log.warning("event=x key=%s", key)',
    'raise Refused(type(exc).__name__) from exc',
    'raise exc.with_traceback(None)',
    'self.last = exc; raise Refused(f"after {self.tries} tries")',
    'raise',
])
def test_the_reader_leaves_a_clean_line_alone(line):
    """The other control: a reader that refused everything would prove nothing either."""
    body = textwrap.indent(line.replace("; ", "\n"), "    ")
    assert _offences(f"try:\n    work()\nexcept Exception as exc:\n{body}") == []


# ── the behaviour half ────────────────────────────────────────────────────────────────────────

MIDDLE = "w7Qz-tarn-velk-90"
KEY = f"pre-{MIDDLE}-post"
#: What a provider's error can look like: the key it refused, in the message and in the body.
FOREIGN = f"Incorrect API key provided: {KEY}. Your request was: hello"

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
MESSAGES = [{"role": "user", "content": "x"}]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string", KEY: 1}}}


def _error(name: str, **attributes) -> Exception:
    """An SDK's error: its class, its numbers, and a text nobody here wrote."""
    return type(name, (Exception,), attributes)(FOREIGN, {"body": FOREIGN})


class _Raises:
    """A client whose every method, however deep, raises ``failure``; awaited or not."""

    def __init__(self, failure: Exception, *, waits: bool = True) -> None:
        self._failure, self._waits = failure, waits

    def __getattr__(self, name: str) -> "_Raises":
        return self

    def __call__(self, *args, **kwargs):
        if not self._waits:
            raise self._failure

        async def run():
            raise self._failure
        return run()


def _fake_module(monkeypatch, name: str, **attributes) -> pytypes.ModuleType:
    module = pytypes.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _backend(provider: str, failure: Exception, monkeypatch):
    """The provider's own backend over a client that raises ``failure``."""
    if provider == "bedrock":
        errors = _fake_module(monkeypatch, "botocore.exceptions",
                              ClientError=type(failure), NoCredentialsError=type("N", (Exception,), {}))
        _fake_module(monkeypatch, "botocore", exceptions=errors)
        backend = BedrockBackend(model="m")
        backend._client = _Raises(failure, waits=False)
        return backend
    if provider == "gemini":            # `chat_with_tools` imports the SDK's types
        def made(**kwargs):
            return pytypes.SimpleNamespace(**kwargs)
        kinds = _fake_module(monkeypatch, "google.genai.types", **{k: made for k in (
            "FunctionDeclaration", "Tool", "Content", "Part", "GenerateContentConfig", "ToolConfig",
            "FunctionCallingConfig", "FunctionCall", "FunctionResponse")})
        genai = _fake_module(monkeypatch, "google.genai", types=kinds)
        _fake_module(monkeypatch, "google", genai=genai)
    cls = {"openai": OpenAIBackend, "anthropic": AnthropicBackend, "groq": GroqBackend,
           "gemini": GeminiBackend}[provider]
    backend = cls(model="m", api_key="k")
    monkeypatch.setattr(backend, "_client", lambda: _Raises(failure))
    return backend


def _printable(record: logging.LogRecord) -> str:
    """Everything of a record a handler can write: rendered, raw, and with its traceback."""
    return "\n".join([logging.Formatter().format(record), record.getMessage(), repr(record.args),
                      repr(record.exc_info), repr(vars(record))])


def _clean(caplog) -> bool:
    return not any(MIDDLE in _printable(r) for r in caplog.records)


REFUSALS = {
    "openai": (_error("AuthenticationError", status_code=401), "AuthenticationError status=401"),
    "anthropic": (_error("PermissionDeniedError", status_code=403), "PermissionDeniedError status=403"),
    "groq": (_error("AuthenticationError", status_code=401), "AuthenticationError status=401"),
    "gemini": (_error("ClientError", code=401), "ClientError status=401"),
    "bedrock": (_error("ClientError", response={"Error": {"Code": "InvalidSignatureException",
                                                          "Message": FOREIGN}}),
                "ClientError code=InvalidSignatureException"),
}


def _check_refusal(caught: InvalidAPIKeyError, failure: Exception, says: str) -> None:
    assert str(caught).endswith(f": {says}")
    assert MIDDLE not in repr(caught) + repr(caught.args)
    printed = "".join(traceback.format_exception(type(caught), caught, caught.__traceback__))
    assert MIDDLE not in printed, "a host logs it with logger.exception"
    assert caught.__context__ is failure, "still there for code"


@pytest.mark.parametrize("call", ["generate", "chat_with_tools"])
@pytest.mark.parametrize("provider", sorted(REFUSALS))
async def test_a_refused_key_is_named_by_class_and_status(provider, call, monkeypatch, caplog):
    failure, says = REFUSALS[provider]
    backend = _backend(provider, failure, monkeypatch)
    args = ("sys", "hello") if call == "generate" else (MESSAGES, TOOLS)
    with caplog.at_level(logging.INFO, logger="cogno_synapse"):
        with pytest.raises(InvalidAPIKeyError) as caught:
            await getattr(backend, call)(*args)
    _check_refusal(caught.value, failure, says)
    assert _clean(caplog)


async def test_a_refused_embedding_key_is_named_by_class_and_status(monkeypatch, caplog):
    failure, says = REFUSALS["openai"]
    embedder = OpenAIEmbedder(api_key="k")
    monkeypatch.setattr(embedder, "_get_client", lambda: _Raises(failure))
    with caplog.at_level(logging.INFO, logger="cogno_synapse"):
        with pytest.raises(InvalidAPIKeyError) as caught:
            await embedder.embed("hello")
    _check_refusal(caught.value, failure, says)
    assert _clean(caplog)


async def test_a_refusal_for_money_is_still_read_behind_the_refused_key(monkeypatch):
    """The message lost the provider's text; :func:`no_credit_refusal` reads it in the chain."""
    failure = type("PermissionDeniedError", (Exception,), {"status_code": 403})(
        "Error code: 403 - insufficient_quota")
    with pytest.raises(InvalidAPIKeyError) as caught:
        await _backend("openai", failure, monkeypatch).generate("sys", "hello")
    assert no_credit_refusal(caught.value) == "insufficient_quota"


@pytest.mark.parametrize("provider", ["openai", "anthropic", "groq", "gemini"])
async def test_a_retryable_error_is_logged_by_class_and_status(provider, monkeypatch, caplog):
    backend = _backend(provider, _error("RateLimitError", status_code=429), monkeypatch)
    with caplog.at_level(logging.INFO, logger="cogno_synapse"):
        with pytest.raises(Exception, match="Incorrect"):        # the SDK's own error, as it came
            await backend.generate("sys", "hello")
    (line,) = [r for r in caplog.records if "event=generate_retryable" in r.getMessage()]
    assert line.getMessage() == (
        f"event=generate_retryable provider={provider} model=m status=429 error=RateLimitError")
    assert _clean(caplog)


async def test_a_schema_that_cannot_be_said_is_logged_by_class(monkeypatch, caplog):
    async def answered(*args, **kwargs):
        return "{}", 1, 1

    hosted, local = OpenAIBackend(model="m", api_key="k"), OllamaBackend(model="m")
    with caplog.at_level(logging.INFO, logger="cogno_synapse"):
        for backend in (hosted, local):
            monkeypatch.setattr(backend, "generate", answered)
            await backend.generate_structured("sys", "hello", schema=SCHEMA, name="r", form="open")
    lines = [r.getMessage() for r in caplog.records if "event=schema_unconvertible" in r.getMessage()]
    assert [line.split("provider=")[1].split()[0] for line in lines] == ["openai", "ollama"]
    assert all(line.endswith("reason=ValueError") for line in lines)
    assert _clean(caplog)


@pytest.mark.parametrize("attributes", [
    {}, {"status_code": FOREIGN}, {"code": FOREIGN}, {"response": {"Error": {"Code": FOREIGN}}},
    {"response": {"Error": FOREIGN}}, {"response": FOREIGN}, {"code": lambda self: FOREIGN},
], ids=["plain", "status_code", "code", "aws-code", "aws-error", "response", "method"])
def test_a_label_is_a_class_and_a_closed_code(attributes):
    """A status that is not a number, or a code that is not one of ours, is somebody's text too."""
    for label in (_obs.error_label, bedrock_backend._refusal_label):
        assert label(_error("Odd", **attributes)) == "Odd"


def test_the_behaviour_check_sees_a_planted_text(caplog):
    """Control: in the message, and in an argument that renders clean."""
    class Quiet:
        def __str__(self):
            return "x"

        def __repr__(self):
            return FOREIGN

    log = logging.getLogger("cogno_synapse.planted")
    with caplog.at_level(logging.INFO, logger="cogno_synapse.planted"):
        log.info("%s", FOREIGN)
        assert not _clean(caplog)
        caplog.clear()
        log.info("%s", Quiet())
        assert not _clean(caplog)
