"""FastAPI adapter contract (design seam S1, tests 1-11) plus the Phase-2 input guards.

The adapter is thin: it maps protocol <-> Pydantic models and delegates every semantic
decision to ToolGuardService.  Tests use httpx.ASGITransport (no sockets, no network).
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from tool_evolution.toolguard.service.api import create_app

from ._results import no_repair_result, rejected_result, repaired_result


def _http_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture()
def app_factory(make_service):
    def _make(**service_kwargs):
        return create_app(make_service(**service_kwargs))

    return _make


REPAIR_BODY = {
    "tool_name": "get_weather",
    "arguments": {"city": "Paris", "unit": "metric"},
    "error": "got an unexpected keyword argument 'unit'",
    "query": 'weather in "Paris"',
    "task_id": "task-42",
    "available_tools": ["get_weather", "get_stock_price"],
}


# ---------------------------------------------------------------------------
# /healthz (S1 #1, #7)
# ---------------------------------------------------------------------------
async def test_healthz_ready(app_factory, ruleset) -> None:
    app = app_factory()
    async with _http_client(app) as client:
        response = await client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["ready"] is True
    assert body["ruleset_version"] == ruleset.version
    assert body["service_version"]
    assert body["uptime_s"] >= 0


async def test_healthz_stays_200_when_degraded(app_factory) -> None:
    app = app_factory(ruleset_override=None)
    async with _http_client(app) as client:
        response = await client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["ready"] is False
    assert body["ruleset_version"] is None


# ---------------------------------------------------------------------------
# /v1/repair (S1 #2-#7)
# ---------------------------------------------------------------------------
async def test_repair_repaired(app_factory, ruleset) -> None:
    app = app_factory(repair_fn=lambda call, active: repaired_result())
    async with _http_client(app) as client:
        response = await client.post("/v1/repair", json=REPAIR_BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "repaired"
    assert body["repaired"] is True
    assert body["arguments"] == {"city": "Paris", "units": "metric"}
    assert body["function_name"] == "get_weather"
    assert body["rules"] == ["coerce_number:page"]
    assert body["schema_valid"] is True
    assert body["ruleset_version"] == ruleset.version
    assert body["latency_ms"] >= 0
    assert len(body["request_id"]) == 12


async def test_repair_no_repair(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result())
    async with _http_client(app) as client:
        response = await client.post("/v1/repair", json=REPAIR_BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "no_repair"
    assert body["repaired"] is False
    assert body["arguments"] is None


async def test_repair_rejected(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: rejected_result())
    async with _http_client(app) as client:
        response = await client.post("/v1/repair", json=REPAIR_BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "rejected"
    assert body["repaired"] is False


async def test_repair_internal_error_is_fail_open(app_factory) -> None:
    def boom(call, active):
        raise RuntimeError("boom")

    app = app_factory(repair_fn=boom)
    async with _http_client(app) as client:
        response = await client.post("/v1/repair", json=REPAIR_BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "error"
    assert body["repaired"] is False
    assert "internal_error" in body["reason"]
    assert "RuntimeError" in body["reason"]


async def test_repair_timeout_is_fail_open(app_factory) -> None:
    import time

    def slow(call, active):
        time.sleep(0.4)
        return repaired_result()

    app = app_factory(repair_fn=slow, timeout_ms=50)
    async with _http_client(app) as client:
        response = await client.post("/v1/repair", json=REPAIR_BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "error"
    assert body["reason"] == "timeout"
    assert body["repaired"] is False
    time.sleep(0.45)


async def test_repair_not_ready(app_factory) -> None:
    app = app_factory(ruleset_override=None)
    async with _http_client(app) as client:
        response = await client.post("/v1/repair", json=REPAIR_BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "not_ready"
    assert body["reason"] == "ruleset_unavailable"


async def test_repair_default_engine_end_to_end(app_factory) -> None:
    """No stub: the real engine repairs through the HTTP adapter."""
    app = app_factory()
    body = {
        "tool_name": "get_weather",
        "arguments": {"city": "Paris", "unit": "metric"},
        "error": "got an unexpected keyword argument 'unit'",
    }
    async with _http_client(app) as client:
        response = await client.post("/v1/repair", json=body)
    assert response.status_code == 200
    payload = response.json()
    assert payload["decision"] == "repaired"
    assert payload["arguments"] == {"city": "Paris", "units": "metric"}


# ---------------------------------------------------------------------------
# input guards (Phase 2)
# ---------------------------------------------------------------------------
async def test_error_too_long_is_422(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result())
    async with _http_client(app) as client:
        response = await client.post("/v1/repair", json={**REPAIR_BODY, "error": "x" * (8 * 1024 + 1)})
    assert response.status_code == 422


async def test_arguments_too_large_is_422(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result())
    async with _http_client(app) as client:
        response = await client.post(
            "/v1/repair",
            json={**REPAIR_BODY, "arguments": {"blob": "x" * (64 * 1024 + 1)}},
        )
    assert response.status_code == 422


async def test_too_many_available_tools_is_422(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result())
    async with _http_client(app) as client:
        response = await client.post(
            "/v1/repair", json={**REPAIR_BODY, "available_tools": [f"tool_{i}" for i in range(257)]}
        )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# /v1/admin/reload (S1 #8, #9)
# ---------------------------------------------------------------------------
async def test_reload_success_changes_version(service_with_ruleset_file, ruleset_factory) -> None:
    service, path = service_with_ruleset_file()
    newer = ruleset_factory(built_at="2026-12-07T00:00:00+00:00")
    newer.dump(path)

    app = create_app(service)
    async with _http_client(app) as client:
        response = await client.post("/v1/admin/reload")
        assert response.status_code == 200
        body = response.json()
        assert body["reloaded"] is True
        assert body["ruleset_version"] == newer.version
        health = (await client.get("/healthz")).json()
        assert health["ruleset_version"] == newer.version


async def test_reload_bad_file_keeps_old_version(service_with_ruleset_file) -> None:
    service, _path = service_with_ruleset_file(dump=False)
    app = create_app(service)
    async with _http_client(app) as client:
        before = (await client.get("/healthz")).json()["ruleset_version"]
        response = await client.post("/v1/admin/reload")
        assert response.status_code == 200
        body = response.json()
        assert body["reloaded"] is False
        assert body["error"]
        assert body["ruleset_version"] == before
        after = (await client.get("/healthz")).json()["ruleset_version"]
        assert after == before


# ---------------------------------------------------------------------------
# /metrics (S1 #10)
# ---------------------------------------------------------------------------
async def test_metrics_endpoint(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: repaired_result())
    async with _http_client(app) as client:
        await client.post("/v1/repair", json=REPAIR_BODY)
        response = await client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    text = response.text
    assert 'toolguard_service_repair_requests_total{decision="repaired"} 1' in text
    assert "toolguard_service_repair_latency_seconds_bucket{" in text
    assert "toolguard_service_repair_latency_seconds_count 1" in text
    assert "toolguard_service_ruleset_info{version=" in text


# ---------------------------------------------------------------------------
# optional API-key auth (S1 #11)
# ---------------------------------------------------------------------------
async def test_auth_key_required_on_v1_and_metrics(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result(), api_key="secret")
    async with _http_client(app) as client:
        # /healthz is exempt
        assert (await client.get("/healthz")).status_code == 200
        # repair without / with wrong key
        assert (await client.post("/v1/repair", json=REPAIR_BODY)).status_code == 401
        assert (
            await client.post("/v1/repair", json=REPAIR_BODY, headers={"X-API-Key": "wrong"})
        ).status_code == 401
        # correct key works
        assert (
            await client.post("/v1/repair", json=REPAIR_BODY, headers={"X-API-Key": "secret"})
        ).status_code == 200
        # metrics also protected, reload too
        assert (await client.get("/metrics")).status_code == 401
        assert (await client.post("/v1/admin/reload")).status_code == 401


async def test_no_auth_configured_means_open_local_demo(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result(), api_key=None)
    async with _http_client(app) as client:
        assert (await client.post("/v1/repair", json=REPAIR_BODY)).status_code == 200
        assert (await client.get("/metrics")).status_code == 200


# ---------------------------------------------------------------------------
# HTTP rate limiting (Phase 1, P0)
# ---------------------------------------------------------------------------
async def test_repair_returns_429_when_rate_limited(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result(), rate_limit=1)
    headers = {"X-API-Key": "same-client"}
    async with _http_client(app) as client:
        first = await client.post("/v1/repair", json=REPAIR_BODY, headers=headers)
        second = await client.post("/v1/repair", json=REPAIR_BODY, headers=headers)
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json() == {"detail": "rate limit exceeded"}


async def test_healthz_and_metrics_not_rate_limited(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result(), rate_limit=1)
    async with _http_client(app) as client:
        # exhaust the window on /v1/repair, then prove the observability routes are exempt
        assert (await client.post("/v1/repair", json=REPAIR_BODY)).status_code == 200
        assert (await client.post("/v1/repair", json=REPAIR_BODY)).status_code == 429
        for _ in range(5):
            assert (await client.get("/healthz")).status_code == 200
            assert (await client.get("/metrics")).status_code == 200


async def test_rate_limited_metric_increments(app_factory) -> None:
    app = app_factory(repair_fn=lambda call, active: no_repair_result(), rate_limit=1)
    headers = {"X-API-Key": "same-client"}
    async with _http_client(app) as client:
        await client.post("/v1/repair", json=REPAIR_BODY, headers=headers)
        await client.post("/v1/repair", json=REPAIR_BODY, headers=headers)
        text = (await client.get("/metrics")).text
    assert "toolguard_service_rate_limited_total 1" in text


# ---------------------------------------------------------------------------
# non-ASCII API key (Phase 2, P0)
# ---------------------------------------------------------------------------
async def test_repair_non_ascii_api_key_is_401(app_factory) -> None:
    # The latin-1 header value reaches the app as the non-ASCII str "café"; comparing it
    # with hmac.compare_digest(str, str) used to raise TypeError -> 500.  It must fail closed.
    app = app_factory(repair_fn=lambda call, active: no_repair_result(), api_key="secret")
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/repair", json=REPAIR_BODY, headers=[(b"X-API-Key", b"caf\xe9")]
        )
    assert response.status_code == 401
    assert response.json() == {"detail": "invalid or missing API key"}
