"""FastMCP adapter for the ToolGuard repair service (thin protocol layer).

Exposes exactly one MCP tool, ``repair_tool_call``, which returns the
``RepairResponse.model_dump()`` dict.  The service does not execute tools; the MCP client
retries with the repaired arguments itself.

Transport: ``stdio`` (default) or ``streamable-http`` (CLI flag ``--transport http``);
stdio writes the protocol to stdout, so JSON request logs go to stderr.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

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


def create_mcp(
    service: ToolGuardService, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT
) -> FastMCP:
    """Wrap the deep service in one FastMCP tool (no business logic here)."""
    server = FastMCP(SERVICE_NAME, instructions=INSTRUCTIONS, host=host, port=port)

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
    configure_logging(config.log_level)
    service = ToolGuardService.from_config(config)
    transport = "streamable-http" if args.transport == "http" else "stdio"
    try:
        server = create_mcp(service, host=args.host, port=args.port)
        server.run(transport=transport)
    finally:
        service.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
