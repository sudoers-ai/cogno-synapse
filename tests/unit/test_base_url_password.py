"""A user and a password in a ``base_url`` are sent as a header, and written nowhere.

The clients are the real ones, each with log lines of its own: the OpenAI SDK, ``httpx`` and ``httpcore``,
or the ``httpx2`` and ``httpcore2`` that a newer SDK brings. Only the socket under them is a fake. Every record of the root logger at DEBUG is read, and so is every
text of the error that comes out.
"""

from __future__ import annotations

import base64
import functools
import importlib
import importlib.machinery
import importlib.util
import ipaddress
import json
import logging
import socket
import sys
import traceback
import types

import httpx
import pytest

from cogno_synapse import OllamaBackend, OllamaEmbedder, OpenAIBackend, OpenAIEmbedder

PASSWORD = "w7Qz-tarn-velk-90"

#: name → (a client of this address, one call of it, the path it asks for under the address)
CLIENTS = {
    "ollama": (lambda url: OllamaBackend(model="m", base_url=url),
               lambda c: c.generate("sys", "hello"), "/api/generate"),
    "ollama-embedder": (lambda url: OllamaEmbedder(model="m", base_url=url),
                        lambda c: c.embed("hello"), "/api/embed"),
    "openai": (lambda url: OpenAIBackend(model="m", api_key="k", base_url=url),
               lambda c: c.generate("sys", "hello"), "/chat/completions"),
    "openai-embedder": (lambda url: OpenAIEmbedder(model="m", api_key="k", base_url=url),
                        lambda c: c.embed("hello"), "/embeddings"),
}

#: A body that each of the four reads as an answer.
BODY = json.dumps({
    "response": "hi", "embeddings": [[0.5]], "id": "1", "object": "x", "created": 1, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
    "data": [{"index": 0, "object": "embedding", "embedding": [0.5]}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()


#: The connection pools that a client may stand on → the client over each one. Both are loggers' names.
STACKS = {"httpcore": "httpx", "httpcore2": "httpx2"}


class Wire:
    """The network under the clients: it keeps what was written, and answers with a status or an error.

    An error is the NAME of a class: each stack translates only its own classes.
    """

    def __init__(self, answer: "int | str") -> None:
        self.answer, self.sent, self.hosts, self.stacks = answer, b"", [], set()

    def under(self, stack: str) -> "_Socket":
        return _Socket(self, stack)


class _Socket:
    """The backend and the stream of one stack, over the one ``Wire``."""

    def __init__(self, wire: Wire, stack: str) -> None:
        self.wire, self.stack = wire, stack

    def _error(self) -> Exception:
        return getattr(importlib.import_module(self.stack), self.wire.answer)("invented")

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.wire.hosts.append((host, port))
        self.wire.stacks.add(self.stack)
        if self.wire.answer == "ConnectError":
            raise self._error()
        return self

    async def write(self, buffer, timeout=None):
        self.wire.sent += buffer

    async def read(self, max_bytes, timeout=None):
        if isinstance(self.wire.answer, str):
            raise self._error()
        return b"HTTP/1.1 %d X\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (
            self.wire.answer, len(BODY), BODY)

    async def aclose(self): ...

    def get_extra_info(self, info):
        return None


def _leaves_the_machine(host) -> bool:
    if host in (None, "", "localhost"):
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:                                     # a name
        return True


@pytest.fixture(autouse=True)
def refused(monkeypatch):
    """No test here reaches a network, whatever client it runs: a fake that is not in place is a failure.

    The list is what was refused. It is read at the end because a client may swallow the refusal.
    """
    seen: "list[tuple]" = []

    def _guard(real, address_of):
        def _call(*args, **kwargs):
            host, port = address_of(*args, **kwargs)
            host = host.decode() if isinstance(host, bytes) else host       # as the event loop gives it
            if _leaves_the_machine(host):
                seen.append((host, port))
                raise AssertionError(f"a real connection was attempted: {host}:{port}")
            return real(*args, **kwargs)
        return _call

    def _of_a_socket(sock, address):
        return address[:2] if sock.family in (socket.AF_INET, socket.AF_INET6) else (None, None)

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, _guard(getattr(socket.socket, name), _of_a_socket))
    # The lookup of a name comes before the connection, and is a request of its own.
    monkeypatch.setattr(socket, "getaddrinfo", _guard(
        socket.getaddrinfo, lambda host, port, *args, **kwargs: (host, port)))
    yield seen
    assert seen == [], "a real connection was attempted"


@pytest.fixture
def wire(monkeypatch, caplog):
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)

    def _install(answer) -> Wire:
        made = Wire(answer)
        for stack in STACKS:
            if importlib.util.find_spec(stack) is None:
                continue
            pool = getattr(importlib.import_module(stack), "AsyncConnectionPool", None)
            if pool is None:
                pytest.fail(f"{stack} has no AsyncConnectionPool: the fake network cannot be installed")
            monkeypatch.setattr(f"{stack}.AsyncConnectionPool",
                                functools.partial(pool, network_backend=made.under(stack)))
        return made
    caplog.set_level(logging.DEBUG)              # the root logger: everybody's lines
    return _install


def _basic(user: str, password: str) -> str:
    return base64.b64encode(f"{user}:{password}".encode()).decode()


def _written(records) -> "list[str]":
    """Every record as a handler could write it: rendered, raw, and with its traceback."""
    return ["\n".join([logging.Formatter().format(r), repr(r.args), repr(vars(r))]) for r in records]


def _texts(failure: BaseException) -> str:
    """Every text of an error, and of the ones behind it."""
    said = "".join(traceback.format_exception(type(failure), failure, failure.__traceback__))
    behind: "BaseException | None" = failure
    while behind is not None:
        said += f"{behind} {behind!r} {behind.args!r}"
        behind = behind.__cause__ or behind.__context__
    return said


@pytest.mark.parametrize("name", CLIENTS)
@pytest.mark.parametrize("answer", [
    200, 400, 401, 404, 429, 500, "ReadTimeout", "ConnectError",
], ids=["200", "400", "401", "404", "429", "500", "timeout", "connect-error"])
async def test_the_password_is_sent_and_never_written(name, answer, wire, caplog):
    make, call, path = CLIENTS[name]
    network = wire(answer)
    client = make(f"http://user:{PASSWORD}@example.com:8080/v1")
    failure = None
    try:
        await call(client)
    except Exception as exc:  # noqa: BLE001 — whatever it is, its texts are read below
        failure = exc
    assert (failure is None) is (answer == 200), repr(failure)

    token = _basic("user", PASSWORD)
    written = _written(caplog.records)
    assert [w for w in written if PASSWORD in w or token in w] == []
    assert failure is None or not any(secret in _texts(failure) for secret in (PASSWORD, token))

    # The absence is over a call that ran: the address was dialled and, when it answered, was told.
    assert set(network.hosts) == {("example.com", 8080)}
    spoke = {record.name.split(".")[0] for record in caplog.records}
    if answer != "ConnectError":
        head = network.sent.decode()
        assert head.startswith(f"POST /v1{path} HTTP/1.1\r\n")
        assert {line.split(": ", 1)[1] for line in head.split("\r\n")
                if line.lower().startswith("authorization:")} == {f"Basic {token}"}
    if isinstance(answer, int):
        stack, = network.stacks
        assert {STACKS[stack], stack} | ({"openai"} if name.startswith("openai") else set()) <= spoke


@pytest.mark.parametrize("name", CLIENTS)
@pytest.mark.parametrize("userinfo, user, password", [
    (f"{PASSWORD}@", PASSWORD, ""),
    (f"{PASSWORD}:@", PASSWORD, ""),
    (f":{PASSWORD}@", "", PASSWORD),
    (f"user:{PASSWORD}%2F%40%3A@", "user", f"{PASSWORD}/@:"),
    (f"user:a:{PASSWORD}@", "user", f"a:{PASSWORD}"),
], ids=["only-a-user", "a-user-and-a-colon", "only-a-password", "escaped", "a-colon-inside"])
async def test_what_is_sent_is_what_httpx_reads_in_the_address(name, userinfo, user, password, wire, caplog):
    make, call, _ = CLIENTS[name]
    network = wire(200)
    await call(make(f"http://{userinfo}example.com:8080/v1/"))
    assert f"\r\nauthorization: basic {_basic(user, password)}\r\n".lower() in network.sent.decode().lower()
    assert [w for w in _written(caplog.records) if PASSWORD in w] == []


@pytest.mark.parametrize("name", CLIENTS)
@pytest.mark.parametrize("password, token", [
    ("pässwörd-ñ-90", "dXNlcjpww6Rzc3fDtnJkLcOxLTkw"),           # UTF-8, and not latin-1
    ("p%C3%A4ssw%C3%B6rd-%C3%B1-90", "dXNlcjpww6Rzc3fDtnJkLcOxLTkw"),
    ("w7Qz%3E%3E%3E%3F%3F%3F~~~", "dXNlcjp3N1F6Pj4+Pz8/fn5+"),   # "+" and "/", and not "-" and "_"
], ids=["accented", "accented-and-escaped", "both-signs-of-base64"])
async def test_the_header_is_the_standard_base64_of_utf_8(name, password, token, wire):
    """The tokens are written out: one computed here would repeat a mistake of the package."""
    make, call, _ = CLIENTS[name]
    network = wire(200)
    await call(make(f"http://user:{password}@example.com:8080/v1"))
    assert [line.split(": ", 1)[1] for line in network.sent.decode().split("\r\n")
            if line.lower().startswith("authorization:")] == [f"Basic {token}"]


@pytest.mark.parametrize("name", CLIENTS)
async def test_an_address_without_them_is_called_as_it_was_given(name, wire):
    make, call, path = CLIENTS[name]
    network = wire(200)
    await call(make("http://example.com:8080/a%40b"))
    head = network.sent.decode().split("\r\n\r\n")[0]
    assert head.startswith(f"POST /a%40b{path} HTTP/1.1\r\n")
    told = [line.split(": ", 1)[1] for line in head.split("\r\n")
            if line.lower().startswith("authorization:")]
    assert told == (["Bearer k"] if name.startswith("openai") else [])


@pytest.mark.parametrize("name", CLIENTS)
@pytest.mark.parametrize("address", [
    f"http://user:12/{PASSWORD}@example.com:8080",         # an unescaped "/": "12" reads as the port
    f"http://user:/{PASSWORD}@example.com",
    f"http://user:{PASSWORD}/x@example.com",               # … and here no port can be read
    f"http://user:12?{PASSWORD}@example.com",
    f"http://user:12#{PASSWORD}@example.com",
    f"http://user:x@example.com/{PASSWORD}@y",
    f"user:{PASSWORD}@example.com:8080",                   # no "http://"
    f"http:/user:{PASSWORD}@example.com",
    f" http://user:{PASSWORD}@example.com",
    f"http://user:{PASSWORD}\n@example.com",
    f"http://user:x@example.com:{PASSWORD}",
])
def test_a_password_that_is_not_where_one_goes_is_refused_at_construction(name, address, wire, caplog):
    network = wire(200)
    with pytest.raises(httpx.InvalidURL) as caught:
        CLIENTS[name][0](address)
    assert "percent-encode" in str(caught.value)
    assert PASSWORD not in _texts(caught.value)
    assert [w for w in _written(caplog.records) if PASSWORD in w] == [] and network.hosts == []


NO_HOST = [f"http://user:{PASSWORD}@//v1", f"http://user:{PASSWORD}@", f"http://user:{PASSWORD}@/v1",
           f"http://user:{PASSWORD}@:8080//v1", f"http://{PASSWORD}@//v1", f"//:{PASSWORD}@//v1"]


@pytest.mark.parametrize("name", CLIENTS)
@pytest.mark.parametrize("address", NO_HOST)
async def test_a_password_with_no_host_to_go_to_is_refused(name, address, wire, caplog):
    """Without the password, "http://…@//v1" would be "http://v1": a host that nobody named."""
    make, call, _ = CLIENTS[name]
    network = wire(200)
    with pytest.raises(httpx.InvalidURL) as caught:
        make(address)
    client = make("http://example.com")
    client.base_url = address                              # … and one that is changed afterwards
    with pytest.raises(httpx.InvalidURL) as caught_later:
        await call(client)
    for refusal in (caught.value, caught_later.value):
        assert refusal.args == ("base_url has a user or a password and no host",)
        assert PASSWORD not in _texts(refusal)
    assert [w for w in _written(caplog.records) if PASSWORD in w] == [] and network.hosts == []


@pytest.mark.parametrize("name", CLIENTS)
@pytest.mark.parametrize("address", ["http://@example.com:8080", "//user:x@example.com", "http://example.com:x"])
def test_only_a_misplaced_password_is_refused_at_construction(name, address):
    """An address that is wrong in another way still says so when it is called."""
    assert CLIENTS[name][0](address).base_url == address


@pytest.mark.parametrize("name", CLIENTS)
async def test_an_address_that_does_not_read_is_not_quoted(name, wire):
    make, call, _ = CLIENTS[name]
    wire(200)
    with pytest.raises(httpx.InvalidURL) as caught:
        await call(make(f"http://example.com:{PASSWORD}"))
    assert "".join(caught.value.args) == "base_url does not read as a URL"
    assert PASSWORD not in "".join(
        traceback.format_exception(caught.type, caught.value, caught.tb))


def test_the_check_sees_a_planted_password(caplog):
    """Control: in the line, in an argument that renders clean, and in a traceback."""
    log = logging.getLogger("somebody.else")
    with caplog.at_level(logging.DEBUG):
        log.debug("calling %s", f"http://user:{PASSWORD}@example.com")
        log.debug("calling %.4s", PASSWORD)
        try:
            raise ValueError(PASSWORD)
        except ValueError:
            log.debug("failed", exc_info=True)
    assert [PASSWORD in w for w in _written(caplog.records)] == [True] * 3


@pytest.mark.parametrize("dial", [
    lambda: socket.create_connection(("192.0.2.1", 80), timeout=1),
    lambda: socket.socket().connect(("192.0.2.1", 80)),
    lambda: socket.socket().connect_ex(("192.0.2.1", 80)),
    lambda: socket.getaddrinfo("192.0.2.1", 80),
], ids=["create_connection", "connect", "connect_ex", "getaddrinfo"])
def test_a_real_connection_is_refused_before_it_leaves(dial, refused):
    with pytest.raises(AssertionError, match=r"^a real connection was attempted: 192\.0\.2\.1:80$"):
        dial()
    assert refused == [("192.0.2.1", 80)]
    refused.clear()                                        # it was the point: not a failure of this test


def test_a_connection_inside_the_machine_is_not_refused():
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(server.getsockname(), timeout=5).close()
    assert socket.getaddrinfo(b"127.0.0.1", 80)


def _stand_in(monkeypatch, **attributes):
    """A module in the place of ``httpcore2``, installed here or not."""
    module = types.ModuleType("httpcore2")
    module.__spec__ = importlib.machinery.ModuleSpec("httpcore2", None)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, "httpcore2", module)
    return module


async def test_the_fake_network_is_put_under_the_second_stack_too(wire, monkeypatch):
    refusal = type("ConnectError", (Exception,), {})
    module = _stand_in(monkeypatch, AsyncConnectionPool=lambda **given: given, ConnectError=refusal)
    network = wire("ConnectError")
    with pytest.raises(refusal):
        await module.AsyncConnectionPool()["network_backend"].connect_tcp("example.com", 8080)
    assert (network.hosts, network.stacks) == ([("example.com", 8080)], {"httpcore2"})


def test_a_stack_that_cannot_take_the_fake_network_fails_the_test(wire, monkeypatch):
    _stand_in(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match="httpcore2 has no AsyncConnectionPool"):
        wire(200)
