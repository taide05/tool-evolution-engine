"""Shared ``RepairResult`` factories used as stub engine outputs across the service tests.

Keeping one definition means a change to the engine result shape updates every adapter test
at once (the stubs cross the same ``repair_fn`` seam in each test module).
"""

from __future__ import annotations

from tool_evolution.toolguard.rules import RepairResult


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


def rejected_result() -> RepairResult:
    return RepairResult(
        kind="missing_required",
        repairable=False,
        proposed=True,
        rules=["fill_required_from_schema:units"],
        function_name="get_weather",
        arguments={"city": "Paris"},
        schema_valid=False,
        schema_errors=["missing required property 'units'"],
        rejected_proposals=["fill_required_from_schema:units: missing required property 'units'"],
        reason="all 1 proposed repair(s) were rejected by schema validation",
    )
