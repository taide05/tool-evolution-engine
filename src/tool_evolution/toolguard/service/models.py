"""Request/response contracts of the ToolGuard online repair service.

The service is *repair-as-a-service*: callers send a failed ``(tool, arguments, error,
query?)`` and receive a deterministic repair proposal — the service never executes the
tool.  ``RepairResponse.repaired`` is only true when the engine accepted a schema-valid
repair; fail-open paths return ``decision="error"``/``"not_ready"`` with
``repaired=False`` (never a fabricated repair).
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# Input guards (oversized payloads are caller errors -> HTTP 422, not fail-open).
MAX_ERROR_CHARS = 8 * 1024
MAX_ARGUMENTS_BYTES = 64 * 1024
MAX_AVAILABLE_TOOLS = 256

Decision = Literal["repaired", "no_repair", "rejected", "error", "not_ready"]


class RepairRequest(BaseModel):
    """One failed tool call handed to the repair service."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    error: str = Field(max_length=MAX_ERROR_CHARS)
    query: str = ""  # task text; enables the learned text extractors
    task_id: str = ""  # optional task identity, mapped onto ToolCall.query_id
    available_tools: list[str] = Field(default_factory=list, max_length=MAX_AVAILABLE_TOOLS)

    @field_validator("arguments")
    @classmethod
    def _arguments_are_bounded_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:  # pragma: no cover - HTTP JSON cannot hit this
            raise ValueError(f"arguments must be JSON-serialisable: {exc}") from exc
        if len(encoded) > MAX_ARGUMENTS_BYTES:
            raise ValueError(
                f"arguments exceed the {MAX_ARGUMENTS_BYTES}-byte input guard "
                f"({len(encoded)} bytes)"
            )
        return value


class RepairResponse(BaseModel):
    """Deterministic repair proposal, or an explicit fail-open decision."""

    request_id: str
    decision: Decision
    repaired: bool
    function_name: str | None = None  # set only when the repaired/proposed function name matters
    arguments: dict[str, Any] | None = None  # repaired arguments; never a rejected proposal
    rules: list[str] = Field(default_factory=list)
    schema_valid: bool = False
    reason: str = ""
    ruleset_version: str | None = None
    latency_ms: float = 0.0


class HealthStatus(BaseModel):
    status: Literal["ok", "degraded"]
    ready: bool
    ruleset_version: str | None = None
    uptime_s: float
    service_version: str


class ReloadResult(BaseModel):
    reloaded: bool
    ruleset_version: str | None = None
    error: str | None = None
