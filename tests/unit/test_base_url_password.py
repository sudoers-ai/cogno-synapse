"""A user and a password in a ``base_url`` are sent as a header, and written nowhere.

The clients are the real ones, each with log lines of its own: the OpenAI SDK, ``httpx`` and ``httpcore``.
Only the socket under them is a fake. Every record of the root logger at DEBUG is read, and so is every
text of the error that comes out.
"""

from __future__ import annotations

import base64
import functools
import json
import logging
import traceback

import httpcore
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


class Wire(httpcore.AsyncNetworkBackend, httpcore.AsyncNetworkStream):
    """The network under ``httpcore``: it keeps what was written, and answers with a status or an error."""

    def __init__(self, answer: "int | Exception") -> None:
        self.answer, self.sent, self.hosts = answer, b"", []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.hosts.append((host, port))
        if isinstance(self.answer, httpcore.ConnectError):
            raise self.answer
        return self

    async def write(self, buffer, timeout=None):
        self.sent += buffer

    async def read(self, max_bytes, timeout=None):
        if isinstance(self.answer, Exception):
            raise self.answer
        return b"HTTP/1.1 %d X\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (
            self.answer, len(BODY), BODY)

    async def aclose(self): ...

    def get_extra_info(self, info):
        return None


@pytest.fixture
def wire(monkeypatch, caplog):
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)

    def _install(answer) -> Wire:
        made = Wire(answer)
        monkeypatch.setattr(httpcore, "AsyncConnectionPool",
                            functools.partial(_POOL, network_backend=made))
        return made
    caplog.set_level(logging.DEBUG)              # the root logger: everybody's lines
    return _install


_POOL = httpcore.AsyncConnectionPool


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
    200, 400, 401, 404, 429, 500, httpcore.ReadTimeout("slow"), httpcore.ConnectError("refused"),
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
    if not isinstance(answer, httpcore.ConnectError):
        head = network.sent.decode()
        assert head.startswith(f"POST /v1{path} HTTP/1.1\r\n")
        assert {line.split(": ", 1)[1] for line in head.split("\r\n")
                if line.lower().startswith("authorization:")} == {f"Basic {token}"}
    if isinstance(answer, int):
        assert {"httpx", "httpcore"} | ({"openai"} if name.startswith("openai") else set()) <= spoke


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
    told = [line for line in head.split("\r\n") if line.lower().startswith("authorization:")]
    assert told == (["Authorization: Bearer k"] if name.startswith("openai") else [])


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
