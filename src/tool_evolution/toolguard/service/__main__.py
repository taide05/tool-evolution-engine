"""Unified service entrypoint.

    python -m tool_evolution.toolguard.service http [--host H] [--port P]
    python -m tool_evolution.toolguard.service mcp  [--transport stdio|http] [--host H] [--port P]

The protocol adapters themselves live in ``api.py`` (FastAPI) and ``mcp_server.py``
(FastMCP); this module only dispatches.
"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tool_evolution.toolguard.service",
        description="ToolGuard online repair service (HTTP or MCP entrypoint)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    http = sub.add_parser("http", help="run the FastAPI service with uvicorn")
    http.add_argument("--host", default="0.0.0.0")
    http.add_argument("--port", type=int, default=8000)

    sub.add_parser("mcp", help="run the FastMCP repair server (remaining args are forwarded)")

    args, remainder = parser.parse_known_args(argv)
    if args.command == "http":
        import uvicorn

        uvicorn.run("tool_evolution.toolguard.service.api:app", host=args.host, port=args.port)
        return 0

    from . import mcp_server

    return mcp_server.main(remainder)


if __name__ == "__main__":
    raise SystemExit(main())
