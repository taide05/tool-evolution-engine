"""Shared API-key comparison for the FastAPI and FastMCP adapters.

One helper, one header name and one 401 detail string so the two protocol surfaces cannot
drift apart.  API keys are an ASCII contract: any non-ASCII ``provided`` or ``expected``
value fails closed *before* comparison, so identical non-ASCII values never match and a bad
header can never become a 500 (``hmac.compare_digest(str, str)`` raises on non-ASCII input).
ASCII values are compared as UTF-8 bytes in constant time.
"""

from __future__ import annotations

import hmac

API_KEY_HEADER = "X-API-Key"
INVALID_KEY_DETAIL = "invalid or missing API key"


def api_key_matches(provided: str | None, expected: str) -> bool:
    """Compare an API key in constant time; either side being non-ASCII fails closed.

    ``expected is None`` (auth disabled) is the caller's decision — this helper always
    requires ``provided`` to match a string.  A non-ASCII ``provided`` or ``expected`` is
    rejected before comparison, so equal non-ASCII values never match and a bad header can
    never raise.
    """
    if provided is None:
        return False
    if not provided.isascii() or not expected.isascii():
        return False
    try:
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
    except UnicodeError:  # defensive: isascii() already rejects unencodable str values
        return False
