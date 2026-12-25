"""The BYOK store, the mask and the validator: what a key's record says, and where a key never goes.

Every key below is invented and has no provider's format.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from cogno_synapse import (
    ApiKeyRecord, ApiKeyStore, InMemoryApiKeyStore, key_validator, mask_key,
)

KEY = "invented-value-number-one"
OTHER = "invented-value-number-two"


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


# ── the mask ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("key,hint", [
    (KEY, "inv…-one"),
    ("k012345678901234wxyz", "k01…wxyz"),    # twenty: the first length that shows anything
    ("k01234567890123wxyz", "****"),         # nineteen
    ("123456789", "****"),                   # nine: seven of them would be nearly the whole key
    ("a", "****"),
    ("", "****"),
])
def test_the_hint_is_the_first_three_and_the_last_four(key, hint):
    assert mask_key(key) == hint


# ── the store ────────────────────────────────────────────────────────────────────────
async def test_a_key_is_stored_once_per_tenant_and_provider():
    store = InMemoryApiKeyStore(now=_Clock())
    assert isinstance(store, ApiKeyStore)
    first = await store.upsert("acme", "openai", KEY, is_valid=True)
    assert first == ApiKeyRecord(tenant_id="acme", provider="openai", key_hint="inv…-one",
                                 is_valid=True, created_at=101.0, updated_at=101.0, id=1)
    other_provider = await store.upsert("acme", "groq", OTHER, is_valid=False)
    other_tenant = await store.upsert("globex", "openai", OTHER, is_valid=True)
    assert (other_provider.id, other_tenant.id) == (2, 3)
    assert await store.list_keys("acme") == [first, other_provider]
    assert await store.list_keys("globex") == [other_tenant]
    assert await store.list_keys("nobody") == []


async def test_a_second_save_replaces_the_value_and_keeps_what_the_row_is():
    store = InMemoryApiKeyStore(now=_Clock())
    first = await store.upsert("acme", "openai", KEY, is_valid=True)
    second = await store.upsert("acme", "openai", OTHER, is_valid=False)
    assert (second.id, second.created_at) == (first.id, first.created_at)
    assert second.updated_at > first.updated_at
    assert (second.key_hint, second.is_valid) == ("inv…-two", False)
    assert await store.get_key("acme", "openai") == OTHER
    assert await store.list_keys("acme") == [second]


async def test_a_key_is_read_by_its_own_tenant_and_gone_once_deleted():
    store = InMemoryApiKeyStore()
    await store.upsert("acme", "openai", KEY, is_valid=True)
    assert await store.get_key("acme", "openai") == KEY
    assert await store.get_key("globex", "openai") is None
    assert await store.get_key("acme", "groq") is None
    assert await store.delete("globex", "openai") is False, "another tenant's delete found it"
    assert await store.delete("acme", "openai") is True
    assert await store.delete("acme", "openai") is False
    assert await store.get_key("acme", "openai") is None
    assert await store.list_keys("acme") == []


async def test_the_value_is_in_no_record_and_in_no_repr():
    store = InMemoryApiKeyStore()
    record = await store.upsert("acme", "openai", KEY, is_valid=True)
    for shown in (repr(record), str(record), repr(vars(record)), repr(await store.list_keys("acme")),
                  repr(store), str(store)):
        assert KEY not in shown
    assert await store.get_key("acme", "openai") == KEY      # CONTROL: the store does hold it


# ── the validator ────────────────────────────────────────────────────────────────────
class _Provider:
    """The HTTP client the shipped probe builds; it remembers what was asked, and with what."""

    def __init__(self, status: int) -> None:
        self.status, self.asked = status, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, headers=None, params=None):
        self.asked.append((url, headers))
        return type("Response", (), {"status_code": self.status})()


@pytest.fixture
def rejecting(monkeypatch):
    provider = _Provider(401)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_kw: provider)
    return provider


async def test_a_provider_with_a_probe_of_its_own_goes_there_and_nowhere_else(rejecting):
    asked: list = []

    async def search_probe(api_key: str) -> bool:
        asked.append(api_key)
        return api_key == KEY

    validate = key_validator({" MySearch ": search_probe})
    assert await validate("mysearch", KEY) is True
    assert await validate(" MySearch ", OTHER) is False
    assert asked == [KEY, OTHER] and rejecting.asked == []


async def test_every_other_provider_goes_to_the_shipped_probe(rejecting):
    async def never(api_key: str) -> bool:
        raise AssertionError("not this one's key")

    for validate in (key_validator({"mysearch": never}), key_validator()):
        rejecting.asked.clear()
        assert await validate("openai", KEY) is False
        assert rejecting.asked == [("https://api.openai.com/v1/models",
                                    {"Authorization": f"Bearer {KEY}"})]
        assert await validate("nobody-knows-it", KEY) is True, "unverifiable is not invalid"
        assert await validate("nobody-knows-it", "") is False
        assert await validate(None, KEY) is True
        assert len(rejecting.asked) == 1


async def test_the_mapping_is_read_once():
    async def yes(api_key: str) -> bool:
        return True

    own = {"mysearch": yes}
    validate = key_validator(own)
    own.clear()
    assert await validate("mysearch", "") is True      # the shipped probe says False to a blank key


async def test_validating_and_storing_write_no_key_on_a_log(rejecting, caplog):
    with caplog.at_level(logging.DEBUG):
        store = InMemoryApiKeyStore()
        for status in (200, 401, 503):
            rejecting.status = status
            await store.upsert("acme", "openai", KEY,
                               is_valid=await key_validator()("openai", KEY))
    assert "event=byok_probe_inconclusive" in caplog.text      # CONTROL: the capture is live
    assert KEY not in caplog.text
