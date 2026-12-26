"""What the tests of ``cogno_synapse.selection`` share: a key store in a dict and a clean environment.

The keys are words that say whose they are, so a failure reads as who would have paid."""

from __future__ import annotations

from typing import Any

import pytest

from cogno_synapse.factory import _KEY_ENV, _OPENAI_COMPATIBLE
from cogno_synapse.selection import KeyRules

#: The environment variable of every provider's platform key.
KEY_ENVS = {**_KEY_ENV, **{name: env for name, (_, env) in _OPENAI_COMPATIBLE.items()}}

#: A console that offers three keys. Nothing else is said: the platform never pays.
RULES = KeyRules(offered=("openai", "anthropic", "xai"))


class Store:
    """``get(tenant_id, "<provider>_key")``. ``failure`` is raised instead of any answer."""

    def __init__(self, failure: "BaseException | None" = None, **keys: Any) -> None:
        self.keys, self.failure = keys, failure
        self.asked: "list[tuple[str, str]]" = []

    async def get(self, tenant_id: str, key: str) -> Any:
        self.asked.append((tenant_id, key))
        if self.failure is not None:
            raise self.failure
        return self.keys.get(key.removesuffix("_key")) if tenant_id == "north" else None


@pytest.fixture
def environment(monkeypatch):
    """No provider key of the machine is seen; ``environment("openai")`` puts the platform's there."""
    for name in {*KEY_ENVS.values(), "OPENAI_REASONING_EFFORT"}:
        monkeypatch.delenv(name, raising=False)

    def platform_has(*providers: str) -> None:
        for provider in providers:
            monkeypatch.setenv(KEY_ENVS[provider], "platform-key")

    return platform_has
