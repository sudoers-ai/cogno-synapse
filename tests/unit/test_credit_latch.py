"""The credit latch: what a status page may say between two calls, and for how long."""

from __future__ import annotations

from types import SimpleNamespace

from cogno_synapse import (
    CREDIT_DEGRADED_SECONDS, CREDIT_OK, NO_CREDITS, CreditLatch, no_credit_refusal,
)

T0 = 1000.0


def test_a_latch_nobody_armed_says_ok():
    """``time.monotonic()`` starts with the machine, so a minute after a boot it is inside any window
    counted from zero. Mutation: without the «never armed» check a fresh process says no_credits."""
    latch = CreditLatch()
    for now in (60.0, T0):
        assert latch.status(now=now) == CREDIT_OK and latch.evidence(now=now) == ""
    assert latch.status() == CREDIT_OK


def test_a_refusal_holds_for_the_window_and_then_ends_by_itself():
    """Mutation: a latch with no end keeps the page degraded after the account has credit again."""
    latch = CreditLatch()
    latch.note("http_402", now=T0)
    last = T0 + CREDIT_DEGRADED_SECONDS
    for inside in (T0, T0 + 1, last - 1):
        assert (latch.status(now=inside), latch.evidence(now=inside)) == (NO_CREDITS, "http_402")
    for outside in (last, last + 1):
        assert (latch.status(now=outside), latch.evidence(now=outside)) == (CREDIT_OK, "")


def test_an_outage_that_goes_on_re_arms_the_window():
    latch = CreditLatch(window_s=10.0)
    latch.note("insufficient_quota", now=T0)
    latch.note("http_402", now=T0 + 9)
    assert latch.status(now=T0 + 18) == NO_CREDITS and latch.evidence(now=T0 + 18) == "http_402"
    assert latch.status(now=T0 + 19) == CREDIT_OK, "the window is the caller's"


def test_the_evidence_is_never_blank_while_the_status_is_not_ok():
    latch = CreditLatch()
    latch.note("", now=T0)
    assert latch.evidence(now=T0) == NO_CREDITS


def test_a_reset_forgets_the_refusal():
    latch = CreditLatch()
    latch.note("http_402", now=T0)
    latch.reset()
    assert latch.status(now=T0) == CREDIT_OK and latch.evidence(now=T0) == ""


def test_the_clock_is_monotonic_when_none_is_passed(monkeypatch):
    """A wall clock can go back, and would hold the latch or drop it. Mutation: ``time.time``."""
    at = [T0]
    monkeypatch.setattr("cogno_synapse.outages.time", SimpleNamespace(monotonic=lambda: at[0]))
    latch, other = CreditLatch(), CreditLatch()
    latch.note(no_credit_refusal(Exception("Error code: 429 - insufficient_quota")))
    assert (latch.status(), latch.evidence()) == (NO_CREDITS, "insufficient_quota")
    assert latch.status(now=T0 + CREDIT_DEGRADED_SECONDS) == CREDIT_OK
    assert other.status() == CREDIT_OK, "two latches share nothing"
    at[0] += CREDIT_DEGRADED_SECONDS
    assert latch.status() == CREDIT_OK
