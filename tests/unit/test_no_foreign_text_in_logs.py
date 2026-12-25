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
from typing import Iterator

import httpx
import pytest

import cogno_synapse
from cogno_synapse import (
    AnthropicBackend,
    BedrockBackend,
    GeminiBackend,
    GroqBackend,
    InvalidAPIKeyError,
    OllamaBackend,
    OllamaEmbedder,
    OpenAIBackend,
    OpenAIEmbedder,
    no_credit_refusal,
)
from cogno_synapse import _obs, bedrock_backend

PKG = Path(cogno_synapse.__file__).parent

# ── the source half ───────────────────────────────────────────────────────────────────────────

_LEVELS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "fatal", "log"}
#: What may be read of a caught exception: its class, a test on it, how many there are, its status,
#: and the labels made of those (which :func:`test_a_label_is_a_class_and_a_closed_code` holds to it).
_SAFE_CALLS = {"type", "isinstance", "len", "status_of", "error_label", "_refusal_label"}
#: Parameters that hold an exception by name, when no annotation says so.
_EXCEPTION_PARAMETERS = {"exc", "err", "error", "exception"}
_Function = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_Binding = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor,
            ast.comprehension)
#: What `traceback` prints by itself: the text of the exception being handled.
_PRINTERS = {"print_exc", "print_exception", "print_last"}
_METHODS = _LEVELS | _PRINTERS
#: What writes with no logger at all.
_BARE = {"print", *(f"{at}{name}.write" for at in ("", "sys.") for name in ("stderr", "stdout"))}
#: Methods that put what they are given inside the object they are called on.
_KEEPERS = {"append", "appendleft", "add", "extend", "insert", "update", "setdefault"}


def _called(node: ast.AST) -> str:
    """The last name of what a call calls: ``warning`` for ``log.warning(...)``."""
    func = getattr(node, "func", None)
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _said(node: ast.AST) -> str:
    """A name as the source writes it, ``self.last`` whole; nothing for any other expression."""
    return node.id if isinstance(node, ast.Name) else (
        ast.unparse(node) if isinstance(node, ast.Attribute) else "")


def _reads(node: ast.AST, tainted: "set[str]") -> bool:
    """Does ``node`` read a caught exception for more than its class or its status?"""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_CALLS:
            return False
        name = _called(node)
        if name in ("format_exc", "exc_info") or (
                name == "exception" and not node.args and not node.keywords):
            return True                       # traceback.format_exc(), sys.exc_info(), task.exception()
        if any(k.arg == "return_exceptions" and not _is_off(k.value) for k in node.keywords):
            return True                       # asyncio.gather: some of what it returns is exceptions
    if _said(node) in tainted:
        return True
    return any(_reads(child, tainted) for child in ast.iter_child_nodes(node))


def _is_off(node: ast.AST) -> bool:
    """A literal ``False``, ``None`` or ``0``: a switch the source leaves off."""
    return isinstance(node, ast.Constant) and not node.value


def _bound(target: "ast.AST | None") -> "set[str]":
    """The names an assignment to ``target`` writes: ``self.last`` is one, ``self`` is not."""
    if isinstance(target, (ast.Name, ast.Attribute)):
        return {_said(target)}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_bound(t) for t in target.elts))
    return _bound(getattr(target, "value", None)) if target is not None else set()


def _targets(node: ast.AST) -> "set[str]":
    targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
    return set().union(*(_bound(t) for t in targets))


def _arguments(function: ast.AST) -> "list[ast.arg]":
    args = function.args                                        # type: ignore[attr-defined]
    return [*args.posonlyargs, *args.args, *args.kwonlyargs,
            *(a for a in (args.vararg, args.kwarg) if a is not None)]


def _spread(nodes: "list[ast.AST]", found: "set[str]") -> "set[str]":
    """``found`` and every name made out of it: an assignment, or a container's method, carries it."""
    found = set(found)
    while True:                               # one may feed the next, so read until it settles
        before = len(found)
        for node in nodes:
            if isinstance(node, _Binding):
                value = getattr(node, "iter", None) or getattr(node, "value", None)
                if value is not None and _reads(value, found):
                    found |= _targets(node)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in _KEEPERS
                    and any(_reads(a, found) for a in [*node.args, *node.keywords])):
                found |= _bound(node.func.value)
        if len(found) == before:
            return found


def _tainted(nodes: "list[ast.AST]") -> "set[str]":
    """The names of ``nodes`` that hold an exception, or something made out of one."""
    found = {n.name for n in nodes if isinstance(n, ast.ExceptHandler) and n.name}
    for node in nodes:
        if isinstance(node, _Function):
            for arg in _arguments(node):
                said = ast.unparse(arg.annotation) if arg.annotation else ""
                if arg.arg in _EXCEPTION_PARAMETERS or "Exception" in said or "Error" in said:
                    found.add(arg.arg)
    return _spread(nodes, found)


def _writes(func: ast.AST, writers: "set[str]", methods: "set[str]" = _METHODS) -> bool:
    """Is ``func`` something that writes what it is called with: one of ``methods``, of any object, or
    one of the names in ``writers``?"""
    if isinstance(func, ast.IfExp):
        return any(_writes(way, writers, methods) for way in (func.body, func.orelse))
    if isinstance(func, ast.Call) and func.args:                # getattr(log, "warning")(...)
        if _called(func) == "getattr" and len(func.args) > 1:
            name = func.args[1]
            return (name.value in methods if isinstance(name, ast.Constant)
                    else "log" in methods and "log" in ast.unparse(func.args[0]).lower())
        return _called(func) == "partial" and _writes(func.args[0], writers, methods)
    return _said(func) in writers or (isinstance(func, ast.Attribute) and func.attr in methods)


def _writers(nodes: "list[ast.AST]", found: "set[str]", methods: "set[str]" = _METHODS) -> "set[str]":
    """``found``, and every other name the source gives to one of ``methods`` or of ``found``:
    ``say = log.warning``, ``from traceback import print_exc as show``, a parameter's default."""
    found = set(found)
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module in ("logging", "traceback", "warnings"):
            found |= {a.asname or a.name for a in node.names if a.name in methods}
    while True:
        before = len(found)
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                if node.value is not None and _writes(node.value, found, methods):
                    found |= _targets(node)
            elif isinstance(node, _Function):
                positional = [*node.args.posonlyargs, *node.args.args]
                defaults = [*zip(reversed(positional), reversed(node.args.defaults)),
                            *zip(node.args.kwonlyargs, node.args.kw_defaults)]
                found |= {a.arg for a, d in defaults if d is not None and _writes(d, found, methods)}
            elif isinstance(node, ast.ClassDef):                # a class's own name is read through it
                said = set().union(*(_targets(n) for n in node.body
                                     if isinstance(n, (ast.Assign, ast.AnnAssign))))
                found |= {f"{holder}.{name}" for name in said & found
                          for holder in ("self", "cls", node.name)}
        if len(found) == before:
            return found


class _Package:
    """What the modules of one package say together: which names write, and which functions write (or
    raise) an argument they are given, directly or by handing it to another one."""

    def __init__(self, sources: "list[str]") -> None:
        self.trees = [ast.parse(source) for source in sources]
        nodes = [node for tree in self.trees for node in ast.walk(tree)]
        self.writers = _writers(nodes, _BARE | _PRINTERS)
        self.printers = _writers(nodes, _PRINTERS, _PRINTERS)
        self.helpers: "dict[str, list[tuple[ast.AST, set[str]]]]" = {}
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.helpers.setdefault(node.name, []).append((node, set()))
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
                for name in _targets(node):
                    self.helpers.setdefault(name.rpartition(".")[2], []).append((node.value, set()))
        bodies = [(function, written, list(ast.walk(function)))
                  for same in self.helpers.values() for function, written in same]
        spread = {(id(function), arg.arg): _spread(inside, {arg.arg})
                  for function, _, inside in bodies for arg in _arguments(function)}
        while True:                           # a helper may hand its argument to another helper
            before = sum(len(written) for _, written, _ in bodies)
            for function, written, inside in bodies:
                raised = _raised(inside)
                for arg in _arguments(function):
                    if arg.arg not in written and any(
                            self.carries(node, spread[id(function), arg.arg], raised)
                            for node in inside if isinstance(node, ast.Call)):
                        written.add(arg.arg)
            if sum(len(written) for _, written, _ in bodies) == before:
                break

    def is_sink(self, node: ast.AST) -> bool:
        """A call that writes a line (or is handed what will), or the building of an error."""
        if not isinstance(node, ast.Call) or _called(node) == "with_traceback":
            return False                      # with_traceback: the same exception, going on
        if _called(node).endswith(("Error", "Exception")):
            return True
        if _called(node) == "exception" and not node.args and not node.keywords:
            return False                      # task.exception() reads one, and writes nothing
        return any(_writes(f, self.writers) for f in [node.func, *node.args])

    def carries(self, node: ast.Call, tainted: "set[str]", raised: "set[int]") -> bool:
        """Does this call write, or put in an error, what ``tainted`` holds?"""
        if (self.is_sink(node) or (id(node) in raised and _called(node) != "with_traceback")) \
                and any(_reads(a, tainted) for a in [*node.args, *node.keywords]):
            return True
        return any(_reads(value, tainted) for function, written in self.helpers.get(_called(node), [])
                   for name, value in _handed(node, function)
                   if name in written or (name == "*" and written))

    def offences(self, tree: ast.Module) -> "list[str]":
        """``line: text`` of every call of ``tree`` that carries an exception's text."""
        functions = [n for n in ast.walk(tree) if isinstance(n, _Function)]
        outside = [n for n in tree.body if not isinstance(n, (*_Function, ast.ClassDef))]
        out: "dict[int, str]" = {}
        for scope in [*([f] for f in functions), outside]:
            nodes = [node for top in scope for node in ast.walk(top)]
            names, raised = _tainted(nodes), _raised(nodes)
            for node in nodes:
                if isinstance(node, ast.Call) and (
                        self._traced(node) or self.carries(node, names, raised)):
                    out[node.lineno] = f"{node.lineno}: {' '.join(ast.unparse(node).split())}"
        return [out[line] for line in sorted(out)]

    def _traced(self, node: ast.Call) -> bool:
        """A line that has the traceback written after it, whatever its arguments are."""
        return self.is_sink(node) and (
            _called(node) == "exception"
            or any(_writes(f, self.printers, _PRINTERS) for f in [node.func, *node.args])
            or any(k.arg in ("exc_info", "stack_info") and not _is_off(k.value)
                   for k in node.keywords))


def _raised(nodes: "list[ast.AST]") -> "set[int]":
    return {id(n.exc) for n in nodes if isinstance(n, ast.Raise)}


def _handed(call: ast.Call, function: ast.AST) -> "Iterator[tuple[str, ast.AST]]":
    """``(parameter, expression)`` of a call to ``function``; ``*`` where the source does not say."""
    args = function.args                                        # type: ignore[attr-defined]
    names = [a.arg for a in [*args.posonlyargs, *args.args]]
    if names[:1] in (["self"], ["cls"]):
        names = names[1:]
    rest = args.vararg.arg if args.vararg else "*"
    starred = False
    for at, value in enumerate(call.args):
        starred = starred or isinstance(value, ast.Starred)
        yield ("*" if starred else names[at] if at < len(names) else rest), value
    known = {a.arg for a in [*args.args, *args.kwonlyargs]}
    for keyword in call.keywords:
        other = args.kwarg.arg if args.kwarg else "*"
        yield (keyword.arg if keyword.arg in known else other) or "*", keyword.value


def _chained(tree: ast.Module) -> "list[str]":
    """``line: text`` of every ``raise`` whose traceback prints the caught exception too.

    ``raise … from exc`` prints it, and so does a new error raised inside a handler with no ``from``
    at all: only ``from None`` leaves it out, and code still finds it at ``__context__``. A handler of
    ``ImportError`` alone may chain it: that text is Python's, about a module, and it says which part
    of an SDK is missing."""
    out: "dict[int, str]" = {}
    for handler in (n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)):
        caught = {_said(n) for n in getattr(handler.type, "elts", [handler.type]) if n is not None}
        if caught and caught <= {"ImportError", "ModuleNotFoundError"}:
            continue
        same = {handler.name, f"{handler.name}.with_traceback"} - {None}
        for node in (n for part in handler.body for n in ast.walk(part)):
            if not isinstance(node, ast.Raise) or node.exc is None:
                continue                      # `raise` alone: the same exception, going on
            again = _said(node.exc) or _said(getattr(node.exc, "func", node.exc))
            if again not in same and not (isinstance(node.cause, ast.Constant)):
                out[node.lineno] = f"{node.lineno}: {' '.join(ast.unparse(node).split())}"
    return [out[line] for line in sorted(out)]


def _offences(source: str) -> "list[str]":
    """The offences of one module that is a package of its own."""
    package = _Package([source])
    return package.offences(package.trees[0])


def _modules() -> "list[Path]":
    return sorted(PKG.rglob("*.py"))


def _package() -> _Package:
    return _Package([path.read_text(encoding="utf-8") for path in _modules()])


def test_no_module_writes_an_exceptions_text():
    package = _package()
    found = [f"{path.relative_to(PKG)}:{line}" for path, tree in zip(_modules(), package.trees)
             for line in package.offences(tree)]
    assert found == [], "name the exception's class (type(exc).__name__), never its text"


def test_no_module_raises_an_error_that_prints_the_provider_s():
    found = [f"{path.relative_to(PKG)}:{line}" for path, tree in zip(_modules(), _package().trees)
             for line in _chained(tree)]
    assert found == [], "raise the new error `from None`"


def test_the_reader_reads_the_package():
    """Control: a reader that found no module, or no log call, would pass over anything."""
    package = _package()
    nodes = [node for tree in package.trees for node in ast.walk(tree)]
    assert sum(package.is_sink(n) for n in nodes) >= 40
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
    'log.warning(msg="event=x error=%s" % exc)',
    'log.log(level=30, msg=str(exc))',
    'traceback.print_exc()',
    'traceback.print_exception(exc, file=out)',
    'sys.stderr.write(str(exc))',
    'say = log.warning; say("event=x error=%s", exc)',
    'say = log.warning if loud else log.info; say("event=x error=%s", exc)',
    'note = log; note.warning("event=x error=%s", exc)',
    'getattr(log, "warning")("event=x error=%s", exc)',
    'getattr(self._log, level)("event=x error=%s", exc)',
    'partial(log.warning, "event=x error=%s")(exc)',
    'loop.call_soon(log.warning, "event=x error=%s", exc)',
    'failed.append(exc); log.warning("event=x failed=%s", failed)',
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


@pytest.mark.parametrize("source", [
    "from logging import warning as say",
    "from warnings import warn as say",
    "say = print",
    "say = sys.stderr.write",
    "class Worker:\n    say = log.warning",
])
def test_the_reader_knows_a_writer_by_its_other_names(source):
    used = "self.say" if source.startswith("class") else "say"
    body = f"def f(self):\n    try:\n        work()\n    except OSError as exc:\n        {used}(str(exc))"
    assert len(_offences(f"{source}\n{body}")) == 1
    assert _offences(f"{source}\n{body.replace('str(exc)', 'type(exc).__name__')}") == []


def test_the_reader_knows_a_printer_and_a_default_by_their_other_names():
    handler = "    try:\n        work()\n    except OSError as exc:\n        "
    assert _offences(f"from traceback import print_exc as show\ndef f():\n{handler}show(file=out)")
    assert _offences(f"def f():\n{handler}loop.call_soon(traceback.print_exc)")
    assert _offences(f"def f(say=log.warning):\n{handler}say(exc)")


#: A function that writes, or raises, what it is given. The last one hands it to another.
HELPERS = {
    "a line": "def note(text):\n    log.warning('event=x error=%s', text)",
    "a line made first": "def note(text):\n    line = f'event=x error={text}'\n    log.warning(line)",
    "a lambda": "note = lambda text: log.warning('event=x error=%s', text)",
    "any number": "def note(*text):\n    log.warning('event=x error=%s', text)",
    "by name": "def note(*, text):\n    log.warning(msg=text)",
    "an error": "def note(text):\n    raise Refused(text)",
    "two steps": "def note(text):\n    last(text)\ndef last(said):\n    print(said)",
}


@pytest.mark.parametrize("name", sorted(HELPERS))
@pytest.mark.parametrize("handed", ["exc", "str(exc)", "*exc.args", "text=exc", "**{'text': exc}"])
def test_the_reader_follows_an_exception_into_a_helper(name, handed):
    """The helper reads no exception, and the call writes no line: the two together do."""
    source = f"{HELPERS[name]}\ntry:\n    work()\nexcept Exception as exc:\n    note(HANDED)"
    assert len(_offences(source.replace("HANDED", handed))) == 1
    assert _offences(source.replace("HANDED", "type(exc).__name__")) == []


def test_the_reader_follows_an_exception_into_a_method_and_leaves_a_clean_helper_alone():
    called = ("    def run(self):\n        try:\n            work()\n        except OSError as exc:\n"
              "            self.note({}, exc)\n")
    writes = "class W:\n    def note(self, what, failure):\n        log.info('event=x %s', what)\n"
    assert len(_offences((writes + called).format("exc"))) == 1
    assert _offences((writes + called).format("'work'")) == []       # `failure` is not written


@pytest.mark.parametrize("handler, line, seen", [
    ("Exception as exc", "raise Refused('refused') from exc", 1),
    ("Exception as exc", "raise Refused(type(exc).__name__) from exc", 1),
    ("Exception as exc", "raise Refused('refused') from exc.__cause__", 1),
    ("Exception as exc", "raise Refused('refused')", 1),
    ("Exception", "raise Refused('refused')", 1),
    ("(ImportError, OSError) as exc", "raise Refused('refused') from exc", 1),
    ("", "raise Refused", 1),
    ("Exception as exc", "raise Refused(type(exc).__name__) from None", 0),
    ("Exception as exc", "raise", 0),
    ("Exception as exc", "raise exc", 0),
    ("Exception as exc", "raise exc.with_traceback(None)", 0),
    ("ImportError as exc", "raise ImportError('pip install the extra') from exc", 0),
])
def test_the_reader_sees_a_raise_that_prints_the_caught_exception(handler, line, seen):
    source = f"try:\n    work()\nexcept {handler}:\n    if refused:\n        {line}"
    assert len(_chained(ast.parse(source))) == seen


@pytest.mark.parametrize("line, seen", [
    ('for r in results: log.warning("event=x error=%s", r)', 1),
    ('log.warning("event=x results=%s", results)', 1),
    ('log.warning("event=x errors=%s", [str(r) for r in results if isinstance(r, Exception)])', 1),
    ('for r in results: log.warning("event=x error=%s", type(r).__name__)', 0),
    ('log.info("event=x done=%d", len(results))', 0),
])
def test_the_reader_sees_the_exceptions_that_gather_returns(line, seen):
    source = ("async def f(jobs):\n    results = await asyncio.gather(*jobs, return_exceptions={})\n"
              f"    {line}")
    assert len(_offences(source.format("True"))) == seen
    assert _offences(source.format("False")) == [], "without the switch, gather raises"


@pytest.mark.parametrize("line", [
    'log.warning("event=x error=%s", type(exc).__name__)',
    'log.warning("event=x status=%s error=%s", status_of(exc), type(exc).__name__)',
    'raise Refused(f"refused: {error_label(exc)}") from None',
    'log.warning("event=x left=%s", isinstance(exc, OSError))',
    'log.warning("event=x key=%s", key)',
    'raise Refused(type(exc).__name__) from None',
    'raise exc.with_traceback(None)',
    'self.last = exc; raise Refused(f"after {self.tries} tries") from None',
    'task.exception()',
    'log.warning(msg="event=x error=" + type(exc).__name__)',
    'say = log.warning; say("event=x error=%s", type(exc).__name__)',
    'say = log.warning; say(msg="event=x")',
    'sys.stderr.write("event=x")',
    'note(exc)',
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


# ── an address that carries a password ────────────────────────────────────────────────────────

@pytest.mark.parametrize("url, said", [
    ("http://localhost:11434", "http://localhost:11434"),
    ("https://example.com/ollama", "https://example.com"),
    (f"http://user:{KEY}@example.com:8080/ollama?token={KEY}#{KEY}", "http://example.com:8080"),
    (f"http://{KEY}@[::1]:11434", "http://[::1]:11434"),
    (f"http://user:12/{KEY}@example.com", "unreadable"),      # a "/" the password did not escape
    (f"http://user:{KEY}/x@example.com", "unreadable"),
    (f"http://user:12?{KEY}@example.com", "unreadable"),
    (f"user:{KEY}@example.com:11434", "unreadable"),
    (f"{KEY}://example.com", "unreadable"),
    (f"http://[{KEY}", "unreadable"),
    ("", "unreadable"),
])
def test_an_address_is_said_by_its_scheme_host_and_port(url, said):
    assert _obs.where(url) == said


def _ollama(kind, base_url: str, answer, monkeypatch) -> "tuple[object, list[httpx.Request]]":
    """An Ollama client over ``answer(path) -> (status, body)``, and the requests it sends."""
    sent: "list[httpx.Request]" = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        status, body = answer(request.url.path)
        return httpx.Response(status, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    made = kind(model="m", base_url=base_url)
    monkeypatch.setattr(made, "_client", lambda: client)
    return made, sent


ADDRESS = f"http://user%40x:{KEY}%2F@example.com:8080/ollama/"


async def test_a_password_in_the_address_is_sent_and_never_written(monkeypatch, caplog):
    """Every line of the call is read, the HTTP client's own among them: it logs the URL it calls."""
    caplog.set_level(logging.INFO)
    embedder, sent = _ollama(
        OllamaEmbedder, ADDRESS,
        lambda path: (404, {}) if path.endswith("/embed") else (200, {"embedding": [0.5]}), monkeypatch)
    assert await embedder.embed("hello") == [0.5]
    backend, more = _ollama(OllamaBackend, ADDRESS, lambda path: (200, {"response": "hi"}), monkeypatch)
    assert (await backend.generate("sys", "hello"))[0] == "hi"
    assert await backend.is_available() is True

    requests = [*sent, *more]
    assert [str(r.url) for r in requests] == [f"http://example.com:8080/ollama/api/{name}" for name in (
        "embed", "embeddings", "generate", "tags")]
    as_httpx_would = httpx.BasicAuth("user@x", f"{KEY}/")
    (told,) = {r.headers["authorization"] for r in requests}
    assert told == next(as_httpx_would.auth_flow(httpx.Request("GET", "http://x"))).headers["authorization"]

    (line,) = [r for r in caplog.records if "event=embed_endpoint_missing" in r.getMessage()]
    assert "base_url=http://example.com:8080 " in line.getMessage()
    assert sum(r.name == "httpx" for r in caplog.records) == 4, "the client's own lines were read"
    assert _clean(caplog)


async def test_an_error_about_an_address_quotes_no_password(monkeypatch):
    async def fails(made, call):
        with pytest.raises((httpx.HTTPStatusError, httpx.InvalidURL)) as caught:
            await call(made)
        printed = "".join(traceback.format_exception(caught.type, caught.value, caught.tb))
        assert MIDDLE not in printed + repr(caught.value.args)
        return caught.type

    calls = {OllamaBackend: lambda b: b.generate("sys", "hello"), OllamaEmbedder: lambda e: e.embed("hello")}
    for kind, call in calls.items():
        refused, _ = _ollama(kind, ADDRESS, lambda path: (500, {}), monkeypatch)
        assert await fails(refused, call) is httpx.HTTPStatusError
        unread, _ = _ollama(kind, f"http://user:{KEY}/x@example.com", lambda path: (200, {}), monkeypatch)
        assert await fails(unread, call) is httpx.InvalidURL


async def test_an_address_without_a_password_is_called_as_it_was_given(monkeypatch):
    backend, sent = _ollama(OllamaBackend, "http://example.com:8080/ollama",
                            lambda path: (200, {"response": "hi"}), monkeypatch)
    await backend.generate("sys", "hello")
    (request,) = sent
    assert str(request.url) == "http://example.com:8080/ollama/api/generate"
    assert "authorization" not in request.headers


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
