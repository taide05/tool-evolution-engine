"""Unit contract for the in-process HTTP rate limiter (Phase 1, P0).

The limiter is a pure sliding-window object with an injectable clock, so these tests need
no HTTP layer.  The HTTP-visible half of the contract (429 + exempt routes) lives in
``test_http_api.py``; the service-level ``ServiceConfig`` parsing is pinned here too.
"""

from __future__ import annotations

import pytest

from tool_evolution.toolguard.service.config import ServiceConfig
from tool_evolution.toolguard.service.ratelimit import RateLimiter


# ---------------------------------------------------------------------------
# sliding-window semantics (injected fixed clock)
# ---------------------------------------------------------------------------
def test_rate_limiter_allows_up_to_limit_then_denies() -> None:
    clock = {"now": 1000.0}
    limiter = RateLimiter(limit_per_minute=2, now=lambda: clock["now"])

    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is False


def test_rate_limiter_recovers_after_window() -> None:
    clock = {"now": 0.0}
    limiter = RateLimiter(limit_per_minute=2, now=lambda: clock["now"])

    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is False

    clock["now"] += 61.0  # one second past the 60 s window
    assert limiter.allow("client-a") is True


def test_rate_limiter_disabled_when_limit_zero() -> None:
    limiter = RateLimiter(limit_per_minute=0, now=lambda: 0.0)

    assert all(limiter.allow("client-a") for _ in range(100))


def test_rate_limiter_windows_are_independent_per_key() -> None:
    clock = {"now": 0.0}
    limiter = RateLimiter(limit_per_minute=1, now=lambda: clock["now"])

    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is False
    assert limiter.allow("client-b") is True


def test_rate_limiter_empty_key_is_anonymous() -> None:
    clock = {"now": 0.0}
    limiter = RateLimiter(limit_per_minute=1, now=lambda: clock["now"])

    assert limiter.allow("") is True
    # the empty key and the explicit anonymous key share one window
    assert limiter.allow("anonymous") is False


# ---------------------------------------------------------------------------
# bounded key table (resource invariant, white-box; LRU eviction is a decision)
# ---------------------------------------------------------------------------
def test_rate_limiter_key_table_is_bounded_under_active_load() -> None:
    """5000 live keys must not grow the table past the hard cap (all keys still active)."""
    limiter = RateLimiter(limit_per_minute=1, now=lambda: 0.0)

    for index in range(5000):
        limiter.allow(f"client-{index}")

    assert len(limiter._hits) <= 4096


def test_rate_limiter_evicts_oldest_key_when_full() -> None:
    """When every tracked key is still active, the least recently allowed key is evicted."""
    limiter = RateLimiter(limit_per_minute=1, now=lambda: 0.0)

    assert limiter.allow("oldest") is True
    assert limiter.allow("oldest") is False  # window exhausted; the key stays tracked

    for index in range(4096):
        assert limiter.allow(f"churn-{index}") is True

    # The table overflowed, so the long-idle key was evicted and starts a fresh window.
    assert limiter.allow("oldest") is True
    assert len(limiter._hits) <= 4096


# ---------------------------------------------------------------------------
# configuration (TOOLGUARD_RATE_LIMIT_PER_MINUTE)
# ---------------------------------------------------------------------------
def test_config_rate_limit_defaults_to_zero() -> None:
    assert ServiceConfig.from_env({}).rate_limit_per_minute == 0


def test_config_parses_rate_limit_from_env() -> None:
    config = ServiceConfig.from_env({"TOOLGUARD_RATE_LIMIT_PER_MINUTE": "42"})
    assert config.rate_limit_per_minute == 42


def test_config_rejects_non_integer_rate_limit() -> None:
    with pytest.raises(ValueError, match="TOOLGUARD_RATE_LIMIT_PER_MINUTE"):
        ServiceConfig.from_env({"TOOLGUARD_RATE_LIMIT_PER_MINUTE": "fast"})
