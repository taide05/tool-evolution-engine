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

Optional rate limiting: when ``TOOLGUARD_RATE_LIMIT_PER_MINUTE`` is positive, ``/v1/*``
allows that many requests per client key (``X-API-Key`` value, else the peer address) per
sliding minute and rejects the rest with HTTP 429 ``{"detail": "rate limit exceeded"}``.
``/healthz`` and ``/metrics`` never pass through the limiter; the default (0) disables it.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse

from .auth import API_KEY_HEADER, INVALID_KEY_DETAIL, api_key_matches
from .config import SERVICE_NAME, SERVICE_VERSION, ServiceConfig, configure_logging
from .models import HealthStatus, ReloadResult, RepairRequest, RepairResponse
from .ratelimit import ANONYMOUS_KEY, RateLimiter
from .service import ToolGuardService

PROMETHEUS_MEDIA_TYPE = "text/plain; version=0.0.4"


def create_app(service: ToolGuardService | None = None) -> FastAPI:
    """Build the HTTP app around a :class:`ToolGuardService`.

    With ``service=None`` (the uvicorn entrypoint) the ruleset is loaded in the lifespan
    startup hook, not at import time; importing this module must not read the artifact or
    spawn the repair thread pool.  Tests inject their own service, which is registered
    immediately so plain ASGI clients (no lifespan) can use the routes.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service is None:
            config = ServiceConfig.from_env()
            configure_logging(config.log_level, config.log_file)
            app.state.service = ToolGuardService.from_config(config)
            app.state.rate_limiter = RateLimiter(config.rate_limit_per_minute)
        yield
        app.state.service.shutdown()

    app = FastAPI(title=SERVICE_NAME, version=SERVICE_VERSION, lifespan=lifespan)
    if service is not None:
        app.state.service = service
        app.state.rate_limiter = RateLimiter(service.config.rate_limit_per_minute)

    def get_service(request: Request) -> ToolGuardService:
        active = getattr(request.app.state, "service", None)
        if active is None:
            raise HTTPException(status_code=503, detail="service not initialised")
        return active

    def require_api_key(
        request: Request,
        x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> None:
        expected = get_service(request).config.api_key
        if expected is None:
            return
        if not api_key_matches(x_api_key, expected):
            raise HTTPException(status_code=401, detail=INVALID_KEY_DETAIL)

    def client_key(request: Request) -> str:
        provided = request.headers.get(API_KEY_HEADER)
        if provided:
            return provided
        if request.client is not None and request.client.host:
            return request.client.host
        return ANONYMOUS_KEY

    def enforce_rate_limit(request: Request) -> None:
        limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
        if limiter is None:
            return
        if limiter.allow(client_key(request)):
            return
        get_service(request).metrics.record_rate_limited()
        raise HTTPException(status_code=429, detail="rate limit exceeded")

    @app.get("/healthz", response_model=HealthStatus)
    def healthz(active: ToolGuardService = Depends(get_service)) -> HealthStatus:
        return active.health()

    @app.post(
        "/v1/repair",
        response_model=RepairResponse,
        dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
    )
    def repair(
        request: RepairRequest, active: ToolGuardService = Depends(get_service)
    ) -> RepairResponse:
        return active.repair(request)

    @app.post(
        "/v1/admin/reload",
        response_model=ReloadResult,
        dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
    )
    def reload(active: ToolGuardService = Depends(get_service)) -> ReloadResult:
        return active.reload()

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_api_key)])
    def metrics(active: ToolGuardService = Depends(get_service)) -> PlainTextResponse:
        return PlainTextResponse(
            active.metrics.render_prometheus(), media_type=PROMETHEUS_MEDIA_TYPE
        )

    return app


app = create_app()
