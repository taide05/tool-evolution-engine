"""FastMCP adapter for the ToolGuard repair service (thin protocol layer).

Exposes exactly one MCP tool, ``repair_tool_call``, which returns the
``RepairResponse.model_dump()`` dict.  The service does not execute tools; the MCP client
retries with the repaired arguments itself.

Transport: ``stdio`` (default) or ``streamable-http`` (CLI flag ``--transport http``);
stdio writes the protocol to stdout, so JSON request logs go to stderr.  When
``TOOLGUARD_SERVICE_KEY`` is set, the streamable-http app requires the same ``X-API-Key``
header as the HTTP API; stdio is trusted local IPC and is never authenticated.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from .auth import API_KEY_HEADER, INVALID_KEY_DETAIL, api_key_matches
from .config import SERVICE_NAME, ServiceConfig, configure_logging
from .models import RepairRequest
from .service import ToolGuardService

MCP_TOOL_NAME = "repair_tool_call"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
INSTRUCTIONS = (
    "ToolGuard repair-as-a-service: propose deterministic, schema-valid repairs for failed "
    "tool calls. The service never executes tools and never fabricates repairs; callers retry "
    "the tool with the returned arguments."
)


class ApiKeyMiddleware:
    """Pure-ASGI middleware requiring ``X-API-Key`` on every HTTP request.

    The comparison is the shared constant-time helper (same one as the HTTP API) so a wrong
    key cannot be probed byte by byte and non-ASCII values fail closed as 401.  Non-HTTP
    scopes (lifespan, websocket) pass through untouched.
    """

    def __init__(self, app: Any, api_key: str) -> None:
        self.app = app
        self._api_key = api_key

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        provided = Headers(scope=scope).get(API_KEY_HEADER)
        if not api_key_matches(provided, self._api_key):
            response = JSONResponse({"detail": INVALID_KEY_DETAIL}, status_code=401)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


class ToolGuardFastMCP(FastMCP):
    """FastMCP whose streamable-http app carries the service API-key middleware.

    ``streamable_http_app()`` builds a fresh Starlette app on each call, so the middleware
    is attached in this override rather than once on an instance the caller may discard.
    """

    def __init__(self, *args: Any, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.api_key = api_key

    def streamable_http_app(self) -> Starlette:
        app = super().streamable_http_app()
        if self.api_key:
            app.add_middleware(ApiKeyMiddleware, api_key=self.api_key)
        return app


def create_mcp(
    service: ToolGuardService,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    api_key: str | None = None,
) -> FastMCP:
    """Wrap the deep service in one FastMCP tool (no business logic here).

    ``api_key`` defaults to ``ServiceConfig.api_key`` (``TOOLGUARD_SERVICE_KEY``): when it
    resolves to a non-empty value the streamable-http transport requires it, matching the
    HTTP API; stdio keeps working exactly as before.
    """
    effective_key = api_key if api_key is not None else service.config.api_key
    server = ToolGuardFastMCP(
        SERVICE_NAME,
        instructions=INSTRUCTIONS,
        host=host,
        port=port,
        api_key=effective_key,
    )

    @server.tool(name=MCP_TOOL_NAME)
    def repair_tool_call(
        tool_name: str,
        arguments: dict[str, Any],
        error: str,
        query: str = "",
    ) -> dict[str, Any]:
        """Propose a deterministic repair for one failed tool call (does not execute it)."""
        request = RepairRequest(
            tool_name=tool_name,
            arguments=arguments or {},
            error=error,
            query=query,
        )
        return service.repair(request).model_dump()

    return server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tool_evolution.toolguard.service.mcp_server",
        description="ToolGuard MCP repair server",
    )
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ruleset", default=None, help="override TOOLGUARD_RULESET_PATH")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = ServiceConfig.from_env()
    if args.ruleset:
        config = replace(config, ruleset_path=Path(args.ruleset))
    configure_logging(config.log_level, config.log_file)
    service = ToolGuardService.from_config(config)
    try:
        server = create_mcp(service, host=args.host, port=args.port)
        if args.transport == "http":
            # server.streamable_http_app() returns the Starlette app with the API-key
            # middleware already attached (when TOOLGUARD_SERVICE_KEY is set); uvicorn serves
            # that app directly, so auth applies before any MCP session is created.
            app = server.streamable_http_app()
            uvicorn.run(app, host=args.host, port=args.port)
        else:
            server.run(transport="stdio")
    finally:
        service.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
