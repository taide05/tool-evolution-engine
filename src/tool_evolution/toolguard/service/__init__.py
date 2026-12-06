"""ToolGuard online repair service: one deep module, two thin protocol adapters.

Public seam:
  * :class:`~tool_evolution.toolguard.service.service.ToolGuardService` — fail-open repair,
    timeout, hot reload, metrics, structured logs;
  * :class:`~tool_evolution.toolguard.service.ruleset.RuleSet` — versioned JSON ruleset;
  * :func:`create_app` — FastAPI HTTP adapter;
  * :func:`create_mcp` — FastMCP MCP adapter.

The adapters are imported lazily so importing the service core never pulls in
FastAPI/MCP, and so Phase-1 code stays importable before the adapters exist.
"""

from __future__ import annotations

from .config import SERVICE_NAME, SERVICE_VERSION, ServiceConfig
from .models import HealthStatus, ReloadResult, RepairRequest, RepairResponse
from .ruleset import (
    FORMAT,
    RuleSet,
    RuleSetCorrupt,
    RuleSetError,
    RuleSetFormatError,
    RuleSetVersionMismatch,
)
from .service import ToolGuardService, default_repair_fn

__all__ = [
    "FORMAT",
    "SERVICE_NAME",
    "SERVICE_VERSION",
    "HealthStatus",
    "ReloadResult",
    "RepairRequest",
    "RepairResponse",
    "RuleSet",
    "RuleSetCorrupt",
    "RuleSetError",
    "RuleSetFormatError",
    "RuleSetVersionMismatch",
    "ServiceConfig",
    "ToolGuardService",
    "create_app",
    "create_mcp",
    "default_repair_fn",
]


def create_app(service: ToolGuardService | None = None):
    """Create the FastAPI app (lazy import: the service core does not require FastAPI)."""
    from .api import create_app as _create_app

    return _create_app(service)


def create_mcp(
    service: ToolGuardService, *, host: str | None = None, port: int | None = None
):
    """Create the FastMCP server exposing ``repair_tool_call`` (lazy import)."""
    from . import mcp_server

    return mcp_server.create_mcp(
        service,
        host=host if host is not None else mcp_server.DEFAULT_HOST,
        port=port if port is not None else mcp_server.DEFAULT_PORT,
    )
