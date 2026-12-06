"""ToolGuardService contract: fail-open, timeout, decisions, reload, observability.

Covers design seam S4 (18-19) and the service-level semantics of S1 (1-7): the
HTTP/MCP adapters are thin, so the decision mapping and fail-open contract are stated
here against the deep module itself with an injected ``repair_fn`` stub.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from tool_evolution.toolguard.rules import RepairResult
from tool_evolution.toolguard.service.models import RepairRequest


def _repaired_result() -> RepairResult:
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


def _no_repair_result() -> RepairResult:
    return RepairResult(
        kind="invalid_value",
        repairable=False,
        proposed=False,
        reason="no type coercion opportunity",
    )


def _rejected_result() -> RepairResult:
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


# ---------------------------------------------------------------------------
# health / readiness (S1 #1, #7)
# ---------------------------------------------------------------------------
def test_health_ready_with_ruleset(make_service, ruleset) -> None:
    service = make_service()
    health = service.health()
    assert health.status == "ok"
    assert health.ready is True
    assert health.ruleset_version == ruleset.version
    assert health.service_version
    assert health.uptime_s >= 0


def test_health_uptime_advances(make_service) -> None:
    service = make_service()
    first = service.health().uptime_s
    time.sleep(0.02)
    assert service.health().uptime_s >= first


def test_not_ready_service_still_starts(make_service, repair_request) -> None:
    service = make_service(ruleset_override=None)
    health = service.health()
    assert health.status == "degraded"
    assert health.ready is False
    assert health.ruleset_version is None

    response = service.repair(repair_request)
    assert response.decision == "not_ready"
    assert response.repaired is False
    assert response.reason == "ruleset_unavailable"
    assert response.ruleset_version is None
    assert response.latency_ms >= 0


# ---------------------------------------------------------------------------
# decision mapping (S1 #2, #3, #4)
# ---------------------------------------------------------------------------
def test_repair_returns_repaired(make_service, ruleset, repair_request) -> None:
    seen: list = []

    def stub(call, active_ruleset):
        seen.append((call, active_ruleset))
        return _repaired_result()

    service = make_service(repair_fn=stub)
    response = service.repair(repair_request)

    assert response.decision == "repaired"
    assert response.repaired is True
    assert response.function_name == "get_weather"
    assert response.arguments == {"city": "Paris", "units": "metric"}
    assert response.rules == ["coerce_number:page"]
    assert response.schema_valid is True
    assert response.reason == "coerced argument types to schema"
    assert response.ruleset_version == ruleset.version
    assert response.latency_ms >= 0
    assert len(response.request_id) == 12
    assert seen and seen[0][1] is ruleset


def test_repair_no_repair(make_service, repair_request) -> None:
    service = make_service(repair_fn=lambda call, ruleset: _no_repair_result())
    response = service.repair(repair_request)
    assert response.decision == "no_repair"
    assert response.repaired is False
    assert response.arguments is None
    assert response.function_name is None
    assert response.reason == "no type coercion opportunity"
    assert response.schema_valid is False


def test_repair_rejected(make_service, repair_request) -> None:
    service = make_service(repair_fn=lambda call, ruleset: _rejected_result())
    response = service.repair(repair_request)
    assert response.decision == "rejected"
    assert response.repaired is False
    assert response.arguments is None
    assert "rejected" in response.reason


def test_request_ids_are_unique(make_service, repair_request) -> None:
    service = make_service(repair_fn=lambda call, ruleset: _no_repair_result())
    first = service.repair(repair_request)
    second = service.repair(repair_request)
    assert first.request_id != second.request_id


# ---------------------------------------------------------------------------
# fail-open + timeout (S1 #5, #6)
# ---------------------------------------------------------------------------
def test_internal_exception_is_fail_open(make_service, repair_request) -> None:
    def boom(call, ruleset):
        raise RuntimeError("boom")

    service = make_service(repair_fn=boom)
    response = service.repair(repair_request)
    assert response.decision == "error"
    assert response.repaired is False
    assert response.arguments is None
    assert "fail_open" in response.reason
    assert "RuntimeError" in response.reason
    assert response.latency_ms >= 0
    # the ruleset was loaded, so the version is still reported for diagnosis
    assert response.ruleset_version


def test_timeout_is_fail_open(make_service, repair_request) -> None:
    def slow(call, ruleset):
        time.sleep(0.4)
        return _repaired_result()

    service = make_service(repair_fn=slow, timeout_ms=50)
    started = time.perf_counter()
    response = service.repair(repair_request)
    elapsed = time.perf_counter() - started
    assert response.decision == "error"
    assert response.reason == "timeout"
    assert response.repaired is False
    assert elapsed < 0.3
    # do not leave the sleeping worker running into the next test file
    time.sleep(0.45)


def test_call_deadline_caps_configured_timeout(make_service, repair_request) -> None:
    def slow(call, ruleset):
        time.sleep(0.4)
        return _repaired_result()

    service = make_service(repair_fn=slow, timeout_ms=5000)
    deadline = time.monotonic() + 0.05
    started = time.perf_counter()
    response = service.repair(repair_request, deadline=deadline)
    assert response.decision == "error"
    assert response.reason == "timeout"
    assert time.perf_counter() - started < 0.3
    time.sleep(0.45)


# ---------------------------------------------------------------------------
# S4 #18: request -> ToolCall mapping
# ---------------------------------------------------------------------------
def test_stub_receives_mapped_tool_call(make_service, ruleset) -> None:
    captured: dict = {}

    def stub(call, active_ruleset):
        captured["call"] = call
        captured["ruleset"] = active_ruleset
        return _no_repair_result()

    service = make_service(repair_fn=stub)
    request = RepairRequest(
        tool_name="get_weather",
        arguments={"city": "Paris", "units": "metric"},
        error="got an unexpected keyword argument 'unit'",
        query='weather in "Paris" today',
        task_id="task-42",
        available_tools=["get_weather", "get_stock_price"],
    )
    service.repair(request)
    call = captured["call"]
    assert call.tool_name == "get_weather"
    assert call.arguments == {"city": "Paris", "units": "metric"}
    assert call.error == "got an unexpected keyword argument 'unit'"
    assert call.query == 'weather in "Paris" today'
    assert call.query_id == "task-42"       # task_id maps onto query_id
    assert call.group == ""
    assert call.available_tools == ["get_weather", "get_stock_price"]
    assert call.recorded_ok is False
    assert call.trace_id  # request id doubles as the trace id
    assert captured["ruleset"] is ruleset


def test_default_repair_fn_runs_the_real_engine(make_service, ruleset_factory) -> None:
    service = make_service(ruleset_override=ruleset_factory())
    request = RepairRequest(
        tool_name="get_weather",
        arguments={"city": "Paris", "unit": "metric"},
        error="got an unexpected keyword argument 'unit'",
    )
    response = service.repair(request)
    assert response.decision == "repaired"
    assert response.arguments == {"city": "Paris", "units": "metric"}
    assert any(rule.startswith("arg_rename:unit->units") for rule in response.rules)


def test_default_repair_fn_honestly_does_not_repair_semantic_errors(make_service, ruleset_factory) -> None:
    service = make_service(ruleset_override=ruleset_factory())
    request = RepairRequest(
        tool_name="get_weather",
        arguments={"city": "ZZ"},
        error="The country code 'ZZ' is not recognized or not supported.",
    )
    response = service.repair(request)
    assert response.decision in {"no_repair", "rejected"}
    assert response.repaired is False


# ---------------------------------------------------------------------------
# hot reload (S4 #19, S1 #8/#9)
# ---------------------------------------------------------------------------
def test_reload_from_file_swaps_version(make_service, ruleset, ruleset_factory, tmp_path: Path) -> None:
    path = tmp_path / "toolguard_ruleset.json"
    ruleset.dump(path)
    service = make_service(ruleset_override=ruleset, ruleset_path=str(path))

    newer = ruleset_factory(built_at="2026-12-07T00:00:00+00:00")
    newer.dump(path)

    result = service.reload()
    assert result.reloaded is True
    assert result.error is None
    assert result.ruleset_version == newer.version
    assert service.health().ruleset_version == newer.version


def test_reload_bad_file_keeps_old_ruleset(make_service, ruleset, tmp_path: Path) -> None:
    path = tmp_path / "toolguard_ruleset.json"
    path.write_text("{this is not json", encoding="utf-8")
    service = make_service(ruleset_override=ruleset, ruleset_path=str(path))
    before = service.health().ruleset_version

    result = service.reload()
    assert result.reloaded is False
    assert result.error
    assert result.ruleset_version == before
    assert service.health().ruleset_version == before


def test_reload_loader_failure_keeps_old_ruleset(make_service, ruleset) -> None:
    def broken_loader():
        raise RuntimeError("cannot read ruleset")

    service = make_service(ruleset_override=ruleset, loader=broken_loader)
    before = ruleset.version
    result = service.reload()
    assert result.reloaded is False
    assert "cannot read ruleset" in result.error
    assert result.ruleset_version == before
    assert service.health().ruleset_version == before


def test_requests_see_old_or_new_ruleset_but_never_a_partial_one(
    make_service, ruleset_factory
) -> None:
    old = ruleset_factory(built_at="2026-12-06T00:00:00+00:00")
    new = ruleset_factory(built_at="2026-12-07T00:00:00+00:00")
    seen: list[str | None] = []

    def stub(call, active_ruleset):
        seen.append(active_ruleset.version)
        return _no_repair_result()

    service = make_service(repair_fn=stub, ruleset_override=old, loader=lambda: new)
    request = RepairRequest(tool_name="get_weather", arguments={"city": "Paris"}, error="boom")
    service.repair(request)
    service.reload()
    service.repair(request)
    assert seen == [old.version, new.version]
    assert old.version != new.version


# ---------------------------------------------------------------------------
# observability: metrics + structured logs (S1 #10, Phase 4)
# ---------------------------------------------------------------------------
def test_metrics_track_decisions_and_latency(make_service) -> None:
    results = iter([_repaired_result(), _no_repair_result(), _rejected_result()])
    service = make_service(repair_fn=lambda call, ruleset: next(results))
    request = RepairRequest(tool_name="get_weather", arguments={"city": "Paris"}, error="boom")
    for _ in range(3):
        service.repair(request)

    text = service.metrics.render_prometheus()
    assert 'toolguard_service_repair_requests_total{decision="repaired"} 1' in text
    assert 'toolguard_service_repair_requests_total{decision="no_repair"} 1' in text
    assert 'toolguard_service_repair_requests_total{decision="rejected"} 1' in text
    assert "toolguard_service_repair_latency_seconds_bucket{le=" in text
    assert "toolguard_service_repair_latency_seconds_count 3" in text
    assert 'toolguard_service_ruleset_info{version="' in text


def test_metrics_track_reloads(make_service, ruleset, ruleset_factory, tmp_path: Path) -> None:
    path = tmp_path / "toolguard_ruleset.json"
    ruleset.dump(path)
    service = make_service(ruleset_override=ruleset, ruleset_path=str(path))
    newer = ruleset_factory(built_at="2026-12-07T00:00:00+00:00")
    newer.dump(path)
    assert service.reload().reloaded is True

    path.write_text("{broken", encoding="utf-8")
    assert service.reload().reloaded is False

    text = service.metrics.render_prometheus()
    assert 'toolguard_service_ruleset_reload_total{result="ok"} 1' in text
    assert 'toolguard_service_ruleset_reload_total{result="error"} 1' in text


def test_repair_emits_one_structured_json_log_line(make_service, repair_request, caplog) -> None:
    service = make_service(repair_fn=lambda call, ruleset: _repaired_result())
    with caplog.at_level(logging.INFO, logger="toolguard.service"):
        response = service.repair(repair_request)

    records = [record for record in caplog.records if record.name == "toolguard.service"]
    assert len(records) == 1
    payload = json.loads(records[0].getMessage())
    assert payload["request_id"] == response.request_id
    assert payload["tool"] == "get_weather"
    assert payload["decision"] == "repaired"
    assert payload["rules"] == ["coerce_number:page"]
    assert payload["latency_ms"] >= 0
    assert payload["ruleset_version"] == response.ruleset_version


def test_fail_open_decision_still_logs_one_json_line(make_service, repair_request, caplog) -> None:
    def boom(call, ruleset):
        raise RuntimeError("boom")

    service = make_service(repair_fn=boom)
    with caplog.at_level(logging.INFO, logger="toolguard.service"):
        service.repair(repair_request)

    records = [record for record in caplog.records if record.name == "toolguard.service"]
    assert len(records) == 1
    payload = json.loads(records[0].getMessage())
    assert payload["decision"] == "error"
    assert payload["event"] == "repair"


def test_reload_emits_structured_json_log(
    make_service, ruleset, ruleset_factory, tmp_path: Path, caplog
) -> None:
    path = tmp_path / "toolguard_ruleset.json"
    ruleset.dump(path)
    service = make_service(ruleset_override=ruleset, ruleset_path=str(path))
    newer = ruleset_factory(built_at="2026-12-07T00:00:00+00:00")
    newer.dump(path)

    with caplog.at_level(logging.INFO, logger="toolguard.service"):
        result = service.reload()

    records = [record for record in caplog.records if record.name == "toolguard.service"]
    assert len(records) == 1
    payload = json.loads(records[0].getMessage())
    assert payload["event"] == "reload"
    assert payload["result"] == "ok"
    assert payload["ruleset_version"] == result.ruleset_version == newer.version


def test_failed_reload_emits_error_log(make_service, ruleset, tmp_path: Path, caplog) -> None:
    path = tmp_path / "toolguard_ruleset.json"
    path.write_text("{broken", encoding="utf-8")
    service = make_service(ruleset_override=ruleset, ruleset_path=str(path))

    with caplog.at_level(logging.INFO, logger="toolguard.service"):
        result = service.reload()

    assert result.reloaded is False
    records = [record for record in caplog.records if record.name == "toolguard.service"]
    assert len(records) == 1
    payload = json.loads(records[0].getMessage())
    assert payload["event"] == "reload"
    assert payload["result"] == "error"
    assert payload["error"]
