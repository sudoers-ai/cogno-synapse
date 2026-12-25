"""
cogno_synapse._address — a ``base_url`` that carries a user and a password.

In a URL they get written down: ``httpx`` logs the URL of each request at INFO and quotes it in
``HTTPStatusError``, and the OpenAI SDK logs it again at DEBUG. So they leave the URL before there is a
request, and travel as the header that ``httpx`` would have made of them.
"""

from __future__ import annotations

import base64
import re

import httpx

#: Where a URL says its host: the scheme, ``//`` and all that comes before the first ``/``, ``?`` or ``#``.
_UP_TO_THE_HOST = re.compile(r"(?:[a-zA-Z][a-zA-Z0-9+.-]*:)?//[^/?#]*")


def _refuse_without_a_host(url: httpx.URL) -> None:
    """Raise when ``url`` has a user or a password and no host to send them to. Without them, the empty
    host of ``http://user:password@//v1`` leaves ``http://v1``: the password would go to ``v1``."""
    if (url.username or url.password) and not url.host:
        raise httpx.InvalidURL("base_url has a user or a password and no host")


def refuse_misplaced_password(base_url: str) -> None:
    """Raise when an ``@`` of ``base_url`` does not end a user and a password, or no host follows them.

    An unescaped ``/``, ``?`` or ``#`` in the password ends the host there: the start of the password
    reads as a port, and the rest of it is the path of every request, which is logged. An address with
    an ``@`` that does not read as a URL at all is refused as well. The error never quotes the address."""
    host = _UP_TO_THE_HOST.match(base_url)
    misplaced = "@" in base_url[host.end() if host else 0:]
    if "@" in base_url and not misplaced:
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL:
            misplaced = True
        else:
            _refuse_without_a_host(url)
    if misplaced:
        raise httpx.InvalidURL("base_url has an '@' that does not end a user and a password: "
                               "percent-encode them ('/' is %2F, '?' is %3F, '#' is %23, '@' is %40)")


def without_password(base_url: str) -> "tuple[str, dict[str, str]]":
    """``(address, headers)``: ``base_url`` without its user and password, and the header that stands for
    them. One that carries neither comes back as it was given, with no header."""
    try:
        url = httpx.URL(base_url)
    except httpx.InvalidURL:                   # its text quotes the part it could not read
        raise httpx.InvalidURL("base_url does not read as a URL") from None
    if not (url.username or url.password):
        return base_url, {}
    _refuse_without_a_host(url)
    told = base64.b64encode(f"{url.username}:{url.password}".encode()).decode()
    return str(url.copy_with(userinfo=b"")), {"Authorization": f"Basic {told}"}
