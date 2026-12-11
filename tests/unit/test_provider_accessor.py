"""The public accessor over the OpenAI-compatible provider table.

The accessor only EXPOSES what ``factory._OPENAI_COMPATIBLE`` already holds. The control here is
a literal copy of that table written out by hand — if the accessor (or the private dict) ever
drifts from these eight byte-identical pairs, one of the two assertions below fails.
"""

from types import MappingProxyType

import pytest

from cogno_synapse import (
    openai_compatible_providers,
    provider_base_url,
    provider_key_env,
)
from cogno_synapse.factory import _OPENAI_COMPATIBLE

# Control: the literal table, independent of the code under test.
_EXPECTED = {
    "deepseek":   ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "moonshot":   ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
    "kimi":       ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
    "grok":       ("https://api.x.ai/v1", "XAI_API_KEY"),
    "xai":        ("https://api.x.ai/v1", "XAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together":   ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "fireworks":  ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
}


def test_golden_accessor_matches_control_and_private_dict():
    """All eight entries are byte-identical: accessor == control == private dict."""
    providers = openai_compatible_providers()

    # Same eight names, no more, no fewer.
    assert set(providers) == set(_EXPECTED) == set(_OPENAI_COMPATIBLE)
    assert len(providers) == 8

    for name, pair in _EXPECTED.items():
        assert providers[name] == pair                 # accessor vs control
        assert providers[name] == _OPENAI_COMPATIBLE[name]  # accessor vs private dict


def test_single_field_accessors_agree_with_the_table():
    for name, (base_url, key_env) in _EXPECTED.items():
        assert provider_base_url(name) == base_url
        assert provider_key_env(name) == key_env


def test_unknown_provider_raises_keyerror():
    with pytest.raises(KeyError):
        provider_base_url("mistral")
    with pytest.raises(KeyError):
        provider_key_env("mistral")


def test_returned_mapping_is_immutable():
    """The host must never be able to mutate the library's table through the accessor."""
    providers = openai_compatible_providers()
    assert isinstance(providers, MappingProxyType)
    with pytest.raises(TypeError):
        providers["deepseek"] = ("http://evil", "EVIL")  # type: ignore[index]
    with pytest.raises(TypeError):
        del providers["deepseek"]  # type: ignore[arg-type]


def test_returned_mapping_is_a_copy(monkeypatch):
    """The proxy is a snapshot taken at call time, not a live view of the private dict.

    A copy-at-call-time accessor keeps the value it saw when it was called; a live view (a
    ``MappingProxyType`` over the private dict itself, no ``dict()`` copy) would reflect a later
    mutation of that dict. Mutate the live ``_OPENAI_COMPATIBLE`` after taking a snapshot and
    confirm the earlier snapshot still shows the original — proof it copied.
    """
    import cogno_synapse.factory as factory  # the module, so monkeypatch hits the live dict

    snapshot = factory.openai_compatible_providers()  # obtained BEFORE the mutation
    original = factory._OPENAI_COMPATIBLE["deepseek"]  # the real original tuple, captured first
    monkeypatch.setitem(factory._OPENAI_COMPATIBLE, "deepseek", ("http://changed", "X"))
    assert snapshot["deepseek"] == original  # the earlier proxy still sees the original → copied
