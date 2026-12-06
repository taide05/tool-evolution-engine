"""FastMCP adapter contract (design seam S2, tests 12-14).

The MCP adapter is thin: one tool, ``repair_tool_call``, returning the
``RepairResponse.model_dump()`` dict.  Tests use the SDK's in-memory connected session
(real MCP protocol, no subprocess pipes, no network).
"""

from __future__ import annotations

import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from tool_evolution.toolguard.rules import RepairResult
from tool_evolution.toolguard.service.mcp_server import MCP_TOOL_NAME, create_mcp


def repaired_result() -> RepairResult:
    return RepairResult(
        kind="invalid_value",
        repairable=True,
        proposed=True,
        rules=["coerce_number:page"],
        function_name="get_weather",
        arguments={"city": "Paris", "units": "metric"},
        schema_valid=True,
        reason="coerced argument types to schema",
    )


def no_repair_result() -> RepairResult:
    return RepairResult(
        kind="invalid_value", repairable=False, proposed=False, reason="no type coercion opportunity"
    )


def payload_of(result) -> dict:
    assert result.isError is False
    return json.loads(result.content[0].text)


@pytest.fixture()
def mcp_server(make_service):
    def _make(**service_kwargs):
        return create_mcp(make_service(**service_kwargs))

    return _make


async def test_list_tools_exposes_repair_tool(mcp_server) -> None:
    server = mcp_server(repair_fn=lambda call, active: no_repair_result())
    async with create_connected_server_and_client_session(server) as session:
        tools = await session.list_tools()
    by_name = {tool.name: tool for tool in tools.tools}
    assert MCP_TOOL_NAME in by_name
    schema = by_name[MCP_TOOL_NAME].inputSchema
    assert {"tool_name", "arguments", "error", "query"} <= set(schema["properties"])
    assert {"tool_name", "arguments", "error"} <= set(schema.get("required") or [])


async def test_call_tool_repaired(mcp_server, ruleset) -> None:
    server = mcp_server(repair_fn=lambda call, active: repaired_result())
    async with create_connected_server_and_client_session(server) as session:
        result = await session.call_tool(
            MCP_TOOL_NAME,
            {
                "tool_name": "get_weather",
                "arguments": {"city": "Paris", "unit": "metric"},
                "error": "got an unexpected keyword argument 'unit'",
                "query": 'weather in "Paris"',
            },
        )
    payload = payload_of(result)
    assert payload["decision"] == "repaired"
    assert payload["repaired"] is True
    assert payload["arguments"] == {"city": "Paris", "units": "metric"}
    assert payload["function_name"] == "get_weather"
    assert payload["ruleset_version"] == ruleset.version
    assert payload["request_id"] and payload["latency_ms"] >= 0


async def test_call_tool_no_repair(mcp_server) -> None:
    server = mcp_server(repair_fn=lambda call, active: no_repair_result())
    async with create_connected_server_and_client_session(server) as session:
        result = await session.call_tool(
            MCP_TOOL_NAME, {"tool_name": "get_weather", "arguments": {}, "error": "boom"}
        )
    payload = payload_of(result)
    assert payload["decision"] == "no_repair"
    assert payload["repaired"] is False


async def test_call_tool_default_engine_end_to_end(mcp_server) -> None:
    server = mcp_server()  # fixture ruleset + real engine
    async with create_connected_server_and_client_session(server) as session:
        result = await session.call_tool(
            MCP_TOOL_NAME,
            {
                "tool_name": "get_weather",
                "arguments": {"city": "Paris", "unit": "metric"},
                "error": "got an unexpected keyword argument 'unit'",
            },
        )
    payload = payload_of(result)
    assert payload["decision"] == "repaired"
    assert payload["arguments"] == {"city": "Paris", "units": "metric"}


async def test_call_tool_fail_open_returns_error_decision(mcp_server) -> None:
    def boom(call, active):
        raise RuntimeError("boom")

    server = mcp_server(repair_fn=boom)
    async with create_connected_server_and_client_session(server) as session:
        result = await session.call_tool(
            MCP_TOOL_NAME, {"tool_name": "get_weather", "arguments": {}, "error": "boom"}
        )
    payload = payload_of(result)
    assert payload["decision"] == "error"
    assert payload["repaired"] is False
    assert "fail_open:internal_error:RuntimeError" in payload["reason"]


async def test_call_tool_not_ready(mcp_server) -> None:
    server = mcp_server(ruleset_override=None)
    async with create_connected_server_and_client_session(server) as session:
        result = await session.call_tool(
            MCP_TOOL_NAME, {"tool_name": "get_weather", "arguments": {}, "error": "boom"}
        )
    payload = payload_of(result)
    assert payload["decision"] == "not_ready"
    assert payload["repaired"] is False
