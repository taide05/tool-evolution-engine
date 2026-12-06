"""FastAPI adapter for the ToolGuard repair service (thin protocol layer).

Endpoints (business failures are always HTTP 200 with an explicit decision; only caller
errors are 4xx):

* ``GET  /healthz``            — always 200; ``{status, ready, ruleset_version, uptime_s, service_version}``
* ``POST /v1/repair``          — ``RepairRequest`` -> ``RepairResponse``
* ``GET  /metrics``            — Prometheus text (version 0.0.4)
* ``POST /v1/admin/reload``    — rebuild + atomically swap the ruleset; old kept on failure

Optional auth: when ``TOOLGUARD_SERVICE_KEY`` is set, ``/v1/*`` and ``/metrics`` require
``X-API-Key`` (constant-time compare); ``/healthz`` is exempt.  Unset means open local
demo mode — production deployments must set the key.
"""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse

from .config import SERVICE_NAME, SERVICE_VERSION, ServiceConfig, configure_logging
from .models import HealthStatus, ReloadResult, RepairRequest, RepairResponse
from .service import ToolGuardService

PROMETHEUS_MEDIA_TYPE = "text/plain; version=0.0.4"


def create_app(service: ToolGuardService | None = None) -> FastAPI:
    """Build the HTTP app around a :class:`ToolGuardService` (injected in tests)."""
    if service is None:
        config = ServiceConfig.from_env()
        configure_logging(config.log_level)
        service = ToolGuardService.from_config(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        service.shutdown()

    app = FastAPI(title=SERVICE_NAME, version=SERVICE_VERSION, lifespan=lifespan)
    app.state.service = service

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        expected = service.config.api_key
        if expected is None:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    @app.get("/healthz", response_model=HealthStatus)
    def healthz() -> HealthStatus:
        return service.health()

    @app.post("/v1/repair", response_model=RepairResponse, dependencies=[Depends(require_api_key)])
    def repair(request: RepairRequest) -> RepairResponse:
        return service.repair(request)

    @app.post(
        "/v1/admin/reload", response_model=ReloadResult, dependencies=[Depends(require_api_key)]
    )
    def reload() -> ReloadResult:
        return service.reload()

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_api_key)])
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(service.metrics.render_prometheus(), media_type=PROMETHEUS_MEDIA_TYPE)

    return app


app = create_app()
