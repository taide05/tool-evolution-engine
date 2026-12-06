"""RuleSet contract (design seam S3, tests 15-17).

* build from sources -> dump -> load round trip preserves schemas/memory/extractors/version;
* content change -> version change; unchanged content -> stable version;
* corrupt JSON / unsupported format / version mismatch raise explicit exceptions.

Only the public seam is touched (``RuleSet.build_from_sources``/``dump``/``load``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tool_evolution.toolguard.service.ruleset import (
    FORMAT,
    RuleSet,
    RuleSetCorrupt,
    RuleSetFormatError,
    RuleSetVersionMismatch,
    compute_version,
)

BUILT_AT = "2026-12-06T00:00:00+00:00"


def _record(
    trace_id: str,
    *,
    model: str = "chatgpt",
    tool_name: str,
    arguments: dict,
    ok: bool,
    query: str = "",
    group: str = "G1_instruction",
) -> dict:
    return {
        "trace_id": trace_id,
        "method": "post",
        "model": model,
        "strategy": "dfs",
        "group": group,
        "query_id": trace_id,
        "try_index": 0,
        "step": 1,
        "tool_name": tool_name,
        "arguments": arguments,
        "observation_ok": ok,
        "observation_error": None,
        "available_tools": [tool_name],
        "valid_data": ok,
        "query": query,
    }


def write_sources(tmp_path: Path) -> tuple[Path, Path]:
    """Write a tiny calls JSONL + solvable-queries dir for build_from_sources()."""
    rows = [
        # five successful weather calls: enough support (>=4 samples) to learn the
        # ``quoted`` extractor for the ``city`` parameter.
        _record("t1", tool_name="get_weather_for_weather",
                arguments={"city": "Paris", "units": "metric"},
                query='What is the weather in "Paris"?', ok=True),
        _record("t2", tool_name="get_weather_for_weather",
                arguments={"city": "Berlin", "units": "metric"},
                query='What is the weather in "Berlin"?', ok=True),
        _record("t3", tool_name="get_weather_for_weather",
                arguments={"city": "Rome", "units": "imperial"},
                query='What is the weather in "Rome"?', ok=True),
        _record("t4", tool_name="get_weather_for_weather",
                arguments={"city": "Oslo", "units": "metric"},
                query='What is the weather in "Oslo"?', ok=True),
        _record("t5", tool_name="get_weather_for_weather",
                arguments={"city": "Lima", "units": "metric"},
                query='What is the weather in "Lima"?', ok=True),
        # one failure (must not enter the success memory)
        _record("t6", tool_name="get_weather_for_weather",
                arguments={"city": "Paris", "unit": "metric"},
                query='What is the weather in "Paris"?', ok=False),
        # four stock successes with an INTEGER parameter: the ruleset must preserve the
        # concrete JSON type of parameter-value modes through the JSON round trip.
        _record("t7", model="gpt-4-0613", tool_name="get_stock_price_for_market",
                arguments={"ticker": "AAPL", "currency": "USD", "limit": 10},
                query='price of "AAPL" with limit 10', ok=True),
        _record("t8", tool_name="get_stock_price_for_market",
                arguments={"ticker": "MSFT", "currency": "USD", "limit": 10},
                query='price of "MSFT" with limit 10', ok=True),
        _record("t9", tool_name="get_stock_price_for_market",
                arguments={"ticker": "GOOG", "currency": "EUR", "limit": 20},
                query='price of "GOOG" with limit 20', ok=True),
        _record("t10", tool_name="get_stock_price_for_market",
                arguments={"ticker": "AMZN", "currency": "USD", "limit": 20},
                query='price of "AMZN" with limit 20', ok=True),
    ]
    calls_path = tmp_path / "calls.jsonl"
    calls_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    queries_dir = tmp_path / "queries"
    queries_dir.mkdir()
    (queries_dir / "q1.json").write_text(
        json.dumps(
            [
                {
                    "query": "What is the weather in Paris?",
                    "api_list": [
                        {
                            "api_name": "get_weather",
                            "tool_name": "weather",
                            "required_parameters": [
                                {"name": "city", "type": "STRING", "description": "city name"}
                            ],
                            "optional_parameters": [
                                {"name": "units", "type": "STRING", "description": "units"}
                            ],
                        },
                        {
                            "api_name": "get_stock_price",
                            "tool_name": "market",
                            "required_parameters": [
                                {"name": "ticker", "type": "STRING", "description": "ticker"}
                            ],
                            "optional_parameters": [
                                {"name": "currency", "type": "STRING", "description": "currency"},
                                {"name": "limit", "type": "INTEGER", "description": "max rows"},
                            ],
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    return calls_path, queries_dir


def resign(payload: dict) -> dict:
    """Recompute the version so structural corruption (not version mismatch) is reached."""
    payload = dict(payload)
    payload.pop("version", None)
    payload["version"] = compute_version(payload)
    return payload


# ---------------------------------------------------------------------------
# S3 #15: build -> dump -> load round trip
# ---------------------------------------------------------------------------
def test_build_dump_load_roundtrip(tmp_path: Path) -> None:
    calls_path, queries_dir = write_sources(tmp_path)
    built = RuleSet.build_from_sources(calls_path, queries_dir, built_at=BUILT_AT)

    assert built.version and len(built.version) == 12
    assert built.source["calls_count"] == 10
    assert built.source["train_models"] == "all"
    assert set(built.schemas) == {"get_weather_for_weather", "get_stock_price_for_market"}
    # schema-fidelity refinement must not change the declared types here
    assert built.schemas["get_stock_price_for_market"].properties["limit"]["type"] == "integer"
    # failures never enter the success memory, all ten successful calls do
    assert built.memory.successful_calls == 9
    # the quoted extractor is learned for ``city`` from five supporting samples
    assert built.extractors.by_param.get("city") == "quoted"
    # typed parameter-value modes (integer ``limit``) survive into the ruleset
    assert built.memory.param_values("get_stock_price_for_market", "limit") == {10: 2, 20: 2}

    out = tmp_path / "toolguard_ruleset.json"
    built.dump(out)
    text = out.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert payload["format"] == FORMAT
    assert payload["version"] == built.version
    assert payload["built_at"] == BUILT_AT
    # composite keys use the unit separator (JSON-escaped in the file)
    assert "\\u001f" in text
    assert any("\u001f" in key for key in payload["memory"]["by_function_param"])

    loaded = RuleSet.load(out)
    assert loaded.schemas == built.schemas
    assert loaded.memory.by_task_function == built.memory.by_task_function
    assert loaded.memory.by_function_param == built.memory.by_function_param
    assert loaded.memory.successful_calls == built.memory.successful_calls
    assert loaded.extractors.by_param == built.extractors.by_param
    assert loaded.extractors.support == built.extractors.support
    assert loaded.version == built.version
    assert loaded.built_at == built.built_at
    assert loaded.source == built.source
    # typed modes survive the round trip (int stays int)
    assert loaded.memory.param_values("get_stock_price_for_market", "limit") == {10: 2, 20: 2}

    # dump -> load -> dump is byte-identical (canonical serialisation)
    loaded.dump(out)
    assert out.read_text(encoding="utf-8") == text


def test_build_from_sources_respects_model_filter(tmp_path: Path) -> None:
    calls_path, queries_dir = write_sources(tmp_path)
    all_models = RuleSet.build_from_sources(calls_path, queries_dir, built_at=BUILT_AT)
    chatgpt_only = RuleSet.build_from_sources(
        calls_path, queries_dir, models={"chatgpt"}, built_at=BUILT_AT
    )
    assert all_models.source["train_models"] == "all"
    assert chatgpt_only.source["train_models"] == "chatgpt"
    # t7 is a gpt-4-0613 call: present in "all", absent from the chatgpt-only ruleset
    assert all_models.memory.successful_calls == 9
    assert chatgpt_only.memory.successful_calls == 8
    assert all_models.version != chatgpt_only.version


# ---------------------------------------------------------------------------
# S3 #16: version = content hash
# ---------------------------------------------------------------------------
def test_version_changes_with_content_and_is_stable() -> None:
    # versions are computed from the serialised payload (version field excluded)
    first = RuleSet.create(
        {"f": _schema()}, built_at=BUILT_AT, source={"calls": "x", "calls_count": 1}
    )
    same = RuleSet.create(
        {"f": _schema()}, built_at=BUILT_AT, source={"calls": "x", "calls_count": 1}
    )
    changed = RuleSet.create(
        {"f": _schema()}, built_at=BUILT_AT, source={"calls": "x", "calls_count": 2}
    )
    assert first.version == same.version
    assert first.version != changed.version
    payload = first.payload()
    assert payload["version"] == first.version
    no_version = {key: value for key, value in payload.items() if key != "version"}
    assert compute_version(no_version) == first.version


def _schema():
    from tool_evolution.toolguard.records import FunctionSchema

    return FunctionSchema(name="f", properties={"x": {"type": "string"}}, required=())


# ---------------------------------------------------------------------------
# S3 #17: corrupt inputs raise explicit exceptions
# ---------------------------------------------------------------------------
def test_invalid_json_raises_corrupt() -> None:
    with pytest.raises(RuleSetCorrupt):
        RuleSet.loads("{not json")


def test_unsupported_format_raises_format_error(tmp_path: Path) -> None:
    calls_path, queries_dir = write_sources(tmp_path)
    payload = RuleSet.build_from_sources(calls_path, queries_dir, built_at=BUILT_AT).payload()
    payload["format"] = "toolguard-ruleset/999"
    with pytest.raises(RuleSetFormatError):
        RuleSet.loads(json.dumps(payload))
    payload.pop("format")
    with pytest.raises(RuleSetFormatError):
        RuleSet.loads(json.dumps(payload))


def test_tampered_content_raises_version_mismatch(tmp_path: Path) -> None:
    calls_path, queries_dir = write_sources(tmp_path)
    payload = RuleSet.build_from_sources(calls_path, queries_dir, built_at=BUILT_AT).payload()
    payload["memory"]["successful_calls"] = 999
    with pytest.raises(RuleSetVersionMismatch):
        RuleSet.loads(json.dumps(payload))


def test_missing_or_malformed_fields_raise_corrupt(tmp_path: Path) -> None:
    calls_path, queries_dir = write_sources(tmp_path)
    base = RuleSet.build_from_sources(calls_path, queries_dir, built_at=BUILT_AT).payload()

    payload = dict(base)
    payload.pop("version")
    with pytest.raises(RuleSetCorrupt):
        RuleSet.loads(json.dumps(payload))

    payload = resign({**base, "schemas": {"broken": 5}})
    with pytest.raises(RuleSetCorrupt):
        RuleSet.loads(json.dumps(payload))

    payload = resign({**base, "memory": {"by_task_function": {"only-two-parts": []},
                                         "by_function_param": {}}})
    with pytest.raises(RuleSetCorrupt):
        RuleSet.loads(json.dumps(payload))

    payload = resign({**base, "extractors": {"by_param": [], "support": {}}})
    with pytest.raises(RuleSetCorrupt):
        RuleSet.loads(json.dumps(payload))
