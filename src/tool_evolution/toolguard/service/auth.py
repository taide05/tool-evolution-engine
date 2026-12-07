"""Shared API-key comparison for the FastAPI and FastMCP adapters.

One helper, one header name and one 401 detail string so the two protocol surfaces cannot
drift apart.  ``hmac.compare_digest`` is constant-time for ``bytes`` but raises
``TypeError`` when given non-ASCII ``str`` values, so both sides are encoded to UTF-8 first
and any value that cannot be encoded fails closed instead of turning a bad header into a
500.  API keys are an ASCII contract: non-ASCII material never matches.
"""

from __future__ import annotations

import hmac

API_KEY_HEADER = "X-API-Key"
INVALID_KEY_DETAIL = "invalid or missing API key"


def api_key_matches(provided: str | None, expected: str) -> bool:
    """Compare an API key in constant time; non-ASCII values fail closed and never raise.

    ``expected is None`` (auth disabled) is the caller's decision — this helper always
    requires ``provided`` to match a string.
    """
    if provided is None:
        return False
    try:
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
    except UnicodeError:  # lone surrogates and friends: keep it a 401, never a 500
        return False
