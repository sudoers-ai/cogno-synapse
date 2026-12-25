"""Which outage an exception is: the provider's payloads, and every way a failure gets wrapped.

The payloads below have the shape the providers send; the organisation, the request and the text
around them are invented.
"""

from __future__ import annotations

import sys

import pytest

from cogno_synapse import InvalidAPIKeyError, no_credit_refusal, unavailable_class

if sys.version_info < (3, 11):
    from exceptiongroup import ExceptionGroup       # what anyio's TaskGroup raises on 3.10

NO_CREDITS = ("Error code: 429 - {'error': {'message': 'You have no credits remaining. Add credits "
              "to continue using the API.', 'type': 'insufficient_quota', 'param': None, 'code': "
              "'credit_balance_exhausted'}}")
BUSY = ("Error code: 429 - {'error': {'message': 'Rate limit reached for some-model in organization "
        "org-x on tokens per min (TPM): Limit 30000', 'type': 'tokens', 'code': "
        "'rate_limit_exceeded'}}")


def _group(*inner: Exception) -> Exception:
    return ExceptionGroup("unhandled errors in a TaskGroup", list(inner))


# ── refused for money ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("text,marker", [
    (NO_CREDITS, "insufficient_quota"),
    ("Error code: 429 - {'error': {'code': 'credit_balance_exhausted'}}", "credit_balance_exhausted"),
    ("Error code: 400 - {'error': {'code': 'billing_hard_limit_reached'}}",
     "billing_hard_limit_reached"),
    ("You have NO CREDITS REMAINING.", "no credits remaining"),
    ("Error code: 400 - Your credit balance is too low to access the API", "credit balance is too low"),
    ("{'error': {'code': 'insufficient_balance'}}", "insufficient_balance"),
    ("Error code: 402 - the upstream said no", "http_402"),
])
def test_a_refusal_for_money_returns_its_evidence(text, marker):
    assert no_credit_refusal(Exception(text)) == marker


@pytest.mark.parametrize("text", [
    BUSY,
    # Gemini says this of a plain rate limit. Mutation: adding "quota exceeded" to the markers
    # reports an outage that is not happening, on every busy minute.
    "429 Quota exceeded for quota metric 'Requests'",
    "Error code: 500 - upstream error",
    "the invoice has 402 lines",
    "",
])
def test_every_other_failure_is_not_one(text):
    """429 is the status of both, and that is why the status alone cannot decide."""
    assert no_credit_refusal(Exception(text)) == ""


def test_402_on_the_exceptions_own_attributes():
    class Response:
        status_code = 402

    for attrs in ({"status_code": 402}, {"http_status": 402}, {"response": Response()}):
        assert no_credit_refusal(type("SDKError", (Exception,), attrs)("boom")) == "http_402", attrs
    assert no_credit_refusal(type("SDKError", (Exception,), {"status_code": "402"})("boom")) == ""


def test_the_provider_text_never_comes_out():
    assert no_credit_refusal(Exception(f"{NO_CREDITS} the prompt was: my secret")) == "insufficient_quota"


# ── the wrappings ────────────────────────────────────────────────────────────────────
def test_a_GROUP_does_not_hide_it():
    """A group has no cause: its members live in ``.exceptions`` and nowhere else.

    Mutation: drop the ``.exceptions`` branch of ``_walk`` and only this test dies."""
    group = _group(ValueError("the other call"), Exception(NO_CREDITS))
    assert group.__cause__ is None and group.__context__ is None
    assert "insufficient_quota" not in str(group), "else the outer text would have been enough"
    assert no_credit_refusal(group) == "insufficient_quota"
    assert no_credit_refusal(_group(_group(Exception(NO_CREDITS)))) == "insufficient_quota"


def test_a_chain_of_causes_or_contexts_does_not_hide_it_either():
    caused = RuntimeError("the wrapper")
    caused.__cause__ = Exception(NO_CREDITS)
    assert no_credit_refusal(caused) == "insufficient_quota"
    during = RuntimeError("while handling it")
    during.__context__ = Exception(NO_CREDITS)
    assert no_credit_refusal(during) == "insufficient_quota"


def _four_deep(inner: Exception) -> Exception:
    """``inner`` four levels down: a group, a group, a wrapper, the wrapper's cause's cause."""
    middle, outer = RuntimeError("the adapter"), RuntimeError("the stage")
    middle.__cause__, outer.__cause__ = inner, middle
    return _group(_group(outer))


def test_a_refusal_FOUR_levels_down_is_still_found():
    """Mutation: a walk of three exceptions reads the two groups and the first wrapper, and
    stops."""
    deep = _four_deep(Exception(NO_CREDITS))
    assert deep.exceptions[0].exceptions[0].__cause__.__cause__.args == (NO_CREDITS,)
    assert no_credit_refusal(deep) == "insufficient_quota"


def test_an_exception_that_cannot_be_PRINTED_says_nothing_and_hides_nothing():
    def broken(self):
        raise RuntimeError("no text for you")

    mute = type("SDKError", (Exception,), {"__str__": broken})()
    with pytest.raises(RuntimeError):
        str(mute)
    assert no_credit_refusal(mute) == ""
    assert no_credit_refusal(_group(mute, Exception(NO_CREDITS))) == "insufficient_quota"


def test_an_attribute_named_exceptions_can_be_anything():
    for odd in (3, ["not an exception"]):
        exc = type("SDKError", (Exception,), {"exceptions": odd})(NO_CREDITS)
        assert no_credit_refusal(exc) == "insufficient_quota"


def test_a_cycle_ends_and_nothing_is_nothing():
    a, b = Exception("a"), Exception("b")
    a.__cause__, b.__cause__ = b, a
    assert no_credit_refusal(a) == "" and no_credit_refusal(None) == ""


# ── the model is gone ────────────────────────────────────────────────────────────────
def _error(name: str, module: str, message: str = "") -> Exception:
    """An instance of a class NAMED like the provider's, living in the provider's module."""
    return type(name, (Exception,), {"__module__": module})(message)


@pytest.mark.parametrize("name,module", [
    ("NotFoundError", "openai"),
    ("NotFoundError", "anthropic._exceptions"),
    ("NotFound", "google.api_core.exceptions"),
    ("ModelDeprecatedError", "cogno_synapse.errors"),
])
def test_a_providers_class_that_says_the_model_is_gone(name, module):
    exc = _error(name, module, "Error code: 404 - the model has been deprecated")
    assert unavailable_class(exc) == name
    assert unavailable_class(_group(ValueError("the other call"), exc)) == name
    assert unavailable_class(_four_deep(exc)) == name


@pytest.mark.parametrize("exc", [
    _error("RateLimitError", "openai", "the model was not found"),     # the class decides, not the text
    _error("NotFoundError", "mystore.documents", "no such document"),  # not a provider's class
    _error("NotFoundError", "openai_compat_shim", "404"),              # a root is matched whole
    InvalidAPIKeyError("rejected"),
    RuntimeError("Error code: 404 - not found"),
    None,
    "not an exception",
], ids=repr)
def test_every_other_failure_is_not_a_missing_model(exc):
    assert unavailable_class(exc) == ""


def test_the_sdks_own_class_is_recognised():
    """The names above are doubles; this is the class the OpenAI backend really lets through."""
    openai = pytest.importorskip("openai", reason="the [openai] extra")
    assert unavailable_class(openai.NotFoundError.__new__(openai.NotFoundError)) == "NotFoundError"
