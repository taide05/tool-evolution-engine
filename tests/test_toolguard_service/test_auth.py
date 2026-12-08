"""Unit contract for the shared API-key helper (Phase 2, P0).

Both adapters (FastAPI and FastMCP) must use exactly one comparison implementation, one
header name and one 401 detail string, so a header rename or text change cannot drift
between the two protocol surfaces.
"""

from __future__ import annotations

from tool_evolution.toolguard.service.auth import (
    API_KEY_HEADER,
    INVALID_KEY_DETAIL,
    api_key_matches,
)


def test_auth_constants_are_stable() -> None:
    assert API_KEY_HEADER == "X-API-Key"
    assert INVALID_KEY_DETAIL == "invalid or missing API key"


def test_api_key_matches_accepts_ascii() -> None:
    assert api_key_matches("secret", "secret") is True


def test_api_key_matches_rejects_wrong_ascii() -> None:
    assert api_key_matches("wrong", "secret") is False
    assert api_key_matches("", "secret") is False
    assert api_key_matches(None, "secret") is False


def test_api_key_matches_rejects_non_ascii_without_raising() -> None:
    # hmac.compare_digest(str, str) raises TypeError on non-ASCII values; the helper must
    # fail closed instead of turning a bad header into a 500.
    assert api_key_matches("café", "secret") is False


def test_api_key_matches_rejects_matching_non_ascii() -> None:
    # Strict ASCII contract: even identical non-ASCII values on both sides must not match.
    assert api_key_matches("café", "café") is False
