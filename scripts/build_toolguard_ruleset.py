"""Build the versioned ToolGuard ruleset JSON consumed by the online repair service.

Inputs (offline, no network):
    --calls    .scratch/toolguard/tool_calls.jsonl (recorded StableToolBench calls)
    --queries  released solvable_queries dir (api_list -> authoritative schemas)

Output:
    data/toolguard_ruleset.json (gitignored; ~1.9 MB) — bundle of schema index (with the
    2026-11-25 fidelity repair), success memory and learned text extractors, stamped with a
    content version.  The service loads this artifact read-only; rebuild + POST
    /v1/admin/reload to hot-swap it without restarting the process.

Usage:
    python scripts/build_toolguard_ruleset.py
    python scripts/build_toolguard_ruleset.py --models fixed-three   # evaluation policy
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tool_evolution.toolguard.service.ruleset import RuleSet  # noqa: E402

DEFAULT_QUERIES = (
    ".scratch/stb/repo/intuit-ai-research-StableToolBench-74f76c1/solvable_queries/test_instruction"
)
DEFAULT_CALLS = ".scratch/toolguard/tool_calls.jsonl"
DEFAULT_OUTPUT = "data/toolguard_ruleset.json"
TRAIN_MODELS = {"chatgpt", "toolllama", "gpt-3.5-turbo-1106"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the ToolGuard service ruleset JSON")
    parser.add_argument("--calls", default=DEFAULT_CALLS)
    parser.add_argument("--queries", default=DEFAULT_QUERIES)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--models",
        choices=["all", "fixed-three"],
        default="all",
        help="training policy: all successful calls (production) or the fixed-three "
        "evaluation training set",
    )
    parser.add_argument(
        "--built-at", default=None, help="ISO8601 build timestamp override (default: now UTC)"
    )
    args = parser.parse_args()

    calls_path = Path(args.calls)
    queries_dir = Path(args.queries)
    if not calls_path.is_file():
        print(f"recorded calls not found: {calls_path}", file=sys.stderr)
        return 2
    if not queries_dir.is_dir():
        print(f"solvable-queries dir not found: {queries_dir}", file=sys.stderr)
        return 2

    started = time.perf_counter()
    ruleset = RuleSet.build_from_sources(
        calls_path,
        queries_dir,
        models=None if args.models == "all" else TRAIN_MODELS,
        models_label="all" if args.models == "all" else "fixed-three",
        built_at=args.built_at,
        source={
            "build_script": "scripts/build_toolguard_ruleset.py",
            "training_policy": args.models,
        },
    )
    elapsed = time.perf_counter() - started

    output = Path(args.output)
    ruleset.dump(output)
    summary = {
        "output": str(output),
        "bytes": output.stat().st_size,
        "version": ruleset.version,
        "built_at": ruleset.built_at,
        "build_seconds": round(elapsed, 3),
        "ruleset_size": ruleset.size(),
        "source": ruleset.source,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
