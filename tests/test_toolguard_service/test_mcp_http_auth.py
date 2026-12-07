"""streamable-http API-key middleware contract (Phase 5, P1).

The stdio transport keeps its contract in ``test_mcp_server.py``; here we pin the HTTP
seam only: ``create_mcp(..., api_key=...)`` must make the FastMCP streamable-http Starlette
app reject requests that do not carry the service ``X-API-Key`` (same value as
``TOOLGUARD_SERVICE_KEY``), while accepting the correct key.
"""

from __future__ import annotations

from starlette.testclient import TestClient

from tool_evolution.toolguard.service.mcp_server import create_mcp

BASE_URL = "http://127.0.0.1:8000"  # FastMCP allows localhost Host headers by default


def _http_app(service, **create_kwargs):
    return create_mcp(service, **create_kwargs).streamable_http_app()


def test_mcp_http_requires_api_key(make_service) -> None:
    app = _http_app(make_service(), api_key="secret")
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.post("/mcp", json={})
    assert response.status_code == 401
    assert response.json() == {"detail": "invalid or missing API key"}


def test_mcp_http_rejects_wrong_key(make_service) -> None:
    app = _http_app(make_service(), api_key="secret")
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.post("/mcp", json={}, headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_mcp_http_accepts_valid_key(make_service) -> None:
    # Without a correct key the middleware never reaches FastMCP; with it, this bare POST is
    # no longer blocked by the auth layer.  FastMCP then answers with its own transport
    # error for an empty body (recorded status: see the assertion), which is not 401.
    app = _http_app(make_service(), api_key="secret")
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.post("/mcp", json={}, headers={"X-API-Key": "secret"})
    assert response.status_code != 401


def test_mcp_http_api_key_defaults_to_service_config(make_service) -> None:
    app = _http_app(make_service(api_key="from-config"))
    with TestClient(app, base_url=BASE_URL) as client:
        without_key = client.post("/mcp", json={})
        with_key = client.post("/mcp", json={}, headers={"X-API-Key": "from-config"})
    assert without_key.status_code == 401
    assert with_key.status_code != 401


def test_mcp_http_non_ascii_key_is_401(make_service) -> None:
    # A latin-1 header value used to reach hmac.compare_digest as a non-ASCII str and blow
    # up with TypeError (500); it must be a plain 401 like any other invalid key.
    app = _http_app(make_service(), api_key="secret")
    with TestClient(app, base_url=BASE_URL, raise_server_exceptions=False) as client:
        response = client.post("/mcp", json={}, headers=[(b"X-API-Key", b"caf\xe9")])
    assert response.status_code == 401
    assert response.json() == {"detail": "invalid or missing API key"}
