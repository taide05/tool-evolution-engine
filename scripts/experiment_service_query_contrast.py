"""Contrast the online service path against the CLI path on recorded failures.

The CLI (``scripts/toolguard_cli.py repair``) builds schemas + success memory but has no
learned extractor map and no task text, so it can only use schema rules and success
memory.  The online service additionally loads the learned extractors and passes the
caller's ``query`` into ``ToolCall.query``; text extraction can therefore repair calls
the CLI path cannot.

This script measures that difference on the recorded failures with the *same* ruleset
(schemas + memory held fixed; only ``extractor_map`` varies).  Failures missing the tool
schema or carrying raw arguments are excluded exactly like the evaluation harness.

Usage:
    python scripts/experiment_service_query_contrast.py
    python scripts/experiment_service_query_contrast.py --ruleset data/toolguard_ruleset.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tool_evolution.toolguard.engine import repair_failure  # noqa: E402
from tool_evolution.toolguard.records import load_calls  # noqa: E402
from tool_evolution.toolguard.rules import classify_error  # noqa: E402
from tool_evolution.toolguard.service.ruleset import RuleSet  # noqa: E402

DEFAULT_RULESET = "data/toolguard_ruleset.json"
DEFAULT_CALLS = ".scratch/toolguard/tool_calls.jsonl"
DEFAULT_OUTPUT = ".scratch/online/query_contrast.json"
MAX_EXAMPLES = 20


def _example(call, result) -> dict:
    return {
        "trace_id": call.trace_id,
        "tool": call.tool_name,
        "error": (call.error or "")[:200],
        "query": (call.query or "")[:200],
        "rules": list(result.rules),
        "arguments": result.arguments,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ruleset", default=DEFAULT_RULESET)
    parser.add_argument("--calls", default=DEFAULT_CALLS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    ruleset_path = Path(args.ruleset)
    calls_path = Path(args.calls)
    if not ruleset_path.is_file():
        print(f"ruleset not found: {ruleset_path}; run scripts/build_toolguard_ruleset.py", file=sys.stderr)
        return 2
    if not calls_path.is_file():
        print(f"recorded calls not found: {calls_path}", file=sys.stderr)
        return 2

    ruleset = RuleSet.load(ruleset_path)
    calls = load_calls(calls_path)
    failures = [
        call
        for call in calls
        if not call.recorded_ok
        and call.tool_name in ruleset.schemas
        and "__raw__" not in call.arguments
    ]

    stats: Counter[str] = Counter()
    service_only_by_kind: Counter[str] = Counter()
    cli_only_by_kind: Counter[str] = Counter()
    service_only_examples: list[dict] = []
    cli_only_examples: list[dict] = []

    for call in failures:
        kind = classify_error(call.error)
        try:
            cli = repair_failure(call, ruleset.schemas, ruleset.memory, None)
            service = repair_failure(call, ruleset.schemas, ruleset.memory, ruleset.extractors)
        except Exception as exc:  # noqa: BLE001 - reported, not hidden
            stats[f"error:{type(exc).__name__}"] += 1
            continue
        stats["failures"] += 1
        if cli.repairable:
            stats["cli_repairable"] += 1
        if service.repairable:
            stats["service_repairable"] += 1
        if service.repairable and not cli.repairable:
            stats["service_only"] += 1
            service_only_by_kind[kind] += 1
            if len(service_only_examples) < MAX_EXAMPLES:
                service_only_examples.append(_example(call, service))
        if cli.repairable and not service.repairable:
            stats["cli_only"] += 1
            cli_only_by_kind[kind] += 1
            if len(cli_only_examples) < MAX_EXAMPLES:
                cli_only_examples.append(_example(call, cli))

    report = {
        "ruleset": str(ruleset_path),
        "ruleset_version": ruleset.version,
        "calls": str(calls_path),
        "total_calls": len(calls),
        "evaluated_failures": len(failures),
        "stats": dict(stats),
        "service_only_by_kind": dict(service_only_by_kind),
        "cli_only_by_kind": dict(cli_only_by_kind),
        "service_only_examples": service_only_examples,
        "cli_only_examples": cli_only_examples,
        "notes": [
            "CLI path = repair_failure(call, schemas, memory, extractor_map=None); "
            "service path = same call with the ruleset's learned extractor_map.",
            "A service-only repair needs a non-empty call.query; it is the measured value of "
            "passing task text into the service.",
            "The ruleset trains on all successful calls (production policy), so memory replay "
            "is available to both arms.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "ruleset_version", "total_calls", "evaluated_failures", "stats",
        "service_only_by_kind", "cli_only_by_kind")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
