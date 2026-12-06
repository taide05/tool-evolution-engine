"""Benchmark the ToolGuard online repair service.

Two measured modes:
  * ``inproc`` — load the ruleset + call ``ToolGuardService.repair()`` directly;
  * ``http``   — spawn a real ``uvicorn`` process, wait for ``/healthz`` readiness, then
    drive ``POST /v1/repair`` over HTTP.

Cold/hot definitions
--------------------
* ``inproc.cold_start_s`` = ``RuleSet.load()`` + service construction (ruleset bytes ->
  ready service, same process);
* ``http.cold_start_s`` = process spawn -> first ready ``/healthz`` (includes interpreter
  start, imports, ruleset load);
* every concurrency level starts after warm-up requests; latency is self-timed around one
  request for in-process calls, and wall-clock around one HTTP round trip for http.

Determinism: no randomness anywhere — fixed payload, fixed request count per level, no
sleep in the repair path.  The same command on the same machine reproduces the numbers.

Usage:
    python scripts/bench_toolguard_service.py                    # both modes
    python scripts/bench_toolguard_service.py --mode inproc
    python scripts/bench_toolguard_service.py --mode http --concurrency 1,4,16 --requests 2000
    python scripts/bench_toolguard_service.py --mode http --http-workers 1,2,4 \
        --output data/toolguard_service_bench_multiworker.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tool_evolution.toolguard.service import (  # noqa: E402
    RepairRequest,
    RuleSet,
    ServiceConfig,
    ToolGuardService,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULESET = "data/toolguard_ruleset.json"
DEFAULT_OUTPUT = "data/toolguard_service_bench.json"
DEFAULT_WARMUP = 10
DEFAULT_PORT = 8030
LATENCY_DECIMALS = 3

# The deterministic CLI example from TOOLGUARD.md / scripts/toolguard_cli.py: one failed
# recorded-style call, no task text.  It exercises the real engine path (classify +
# schema lookup + ladder + schema validation) without any I/O.
DEFAULT_PAYLOAD = {
    "tool_name": "trends_for_youtube_music_api_detailed",
    "arguments": {"country": "ZZ"},
    "error": "The country code 'ZZ' is not recognized or not supported.",
}


def _percentile(values: list[float], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((percent / 100.0) * (len(ordered) - 1)))
    return ordered[min(max(index, 0), len(ordered) - 1)]


def _measure(
    requests: int,
    concurrency: int,
    call,
    classify,
) -> dict:
    """Run ``requests`` calls through ``concurrency`` threads and summarise latencies."""
    latencies: list[float] = []
    decisions: Counter[str] = Counter()
    errors = 0
    lock = threading.Lock()

    def one() -> None:
        nonlocal errors
        started = time.perf_counter()
        try:
            result = call()
        except Exception:  # noqa: BLE001 - counted as a benchmark error
            elapsed = time.perf_counter() - started
            with lock:
                latencies.append(elapsed)
                errors += 1
            return
        elapsed = time.perf_counter() - started
        decision = classify(result)
        with lock:
            latencies.append(elapsed)
            decisions[decision] += 1
            if decision in ("error", "not_ready"):
                errors += 1

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(lambda _index: one(), range(requests)))
    wall = time.perf_counter() - started

    latencies_ms = [value * 1000.0 for value in latencies]
    return {
        "concurrency": concurrency,
        "requests": requests,
        "wall_s": round(wall, 3),
        "rps": round(requests / wall, 2) if wall > 0 else 0.0,
        "p50_ms": round(_percentile(latencies_ms, 50), LATENCY_DECIMALS),
        "p90_ms": round(_percentile(latencies_ms, 90), LATENCY_DECIMALS),
        "p99_ms": round(_percentile(latencies_ms, 99), LATENCY_DECIMALS),
        "max_ms": round(max(latencies_ms), LATENCY_DECIMALS),
        "min_ms": round(min(latencies_ms), LATENCY_DECIMALS),
        "error_rate": round(errors / requests, 4) if requests else 0.0,
        "decision_counts": dict(decisions),
    }


def _environment() -> dict:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "total_memory_bytes": _total_memory_bytes(),
    }


def _total_memory_bytes() -> int | None:
    try:  # Windows
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
    except Exception:  # noqa: BLE001 - best effort only
        pass
    return None


def _warmup(call, times: int) -> None:
    for _ in range(times):
        call()


def _load_ruleset(ruleset_path: Path) -> tuple[RuleSet, float]:
    started = time.perf_counter()
    ruleset = RuleSet.load(ruleset_path)
    return ruleset, time.perf_counter() - started


def _read_version(ruleset_path: Path) -> str:
    """Read the stamped version without constructing the RuleSet (cheap metadata probe)."""
    return json.loads(ruleset_path.read_text(encoding="utf-8")).get("version", "")


def run_inproc(
    ruleset_path: Path,
    concurrency_levels: list[int],
    requests: int,
    payload: dict,
    warmup: int,
) -> dict:
    ruleset, load_s = _load_ruleset(ruleset_path)
    service = ToolGuardService(
        ruleset,
        ServiceConfig(ruleset_path=ruleset_path, workers=max(concurrency_levels)),
    )
    try:
        request = RepairRequest(**payload)

        def call():
            return service.repair(request)

        _warmup(call, warmup)
        levels = [
            _measure(requests, concurrency, call, lambda response: response.decision)
            for concurrency in concurrency_levels
        ]
        return {
            "cold_start_s": round(load_s, 3),
            "cold_start_definition": "RuleSet.load(ruleset) + service construction (same process)",
            "ruleset_load_s": round(load_s, 3),
            "warmup_requests": warmup,
            "levels": levels,
        }
    finally:
        service.shutdown()


def run_http(
    ruleset_path: Path,
    concurrency_levels: list[int],
    requests: int,
    payload: dict,
    warmup: int,
    port: int,
    workers: int = 1,
    startup_timeout_s: float = 120.0,
) -> dict:
    import httpx

    log_path = Path(".scratch/online") / f"bench_uvicorn_{port}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TOOLGUARD_RULESET_PATH"] = str(ruleset_path.resolve())
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "tool_evolution.toolguard.service.api:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if workers > 1:  # single-process baseline stays spawn-free
        cmd += ["--workers", str(workers)]
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=log)
        try:
            health_url = f"http://127.0.0.1:{port}/healthz"
            cold_start_s = None
            while time.perf_counter() - started < startup_timeout_s:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"uvicorn exited during startup (see {log_path})"
                    )
                try:
                    with urllib.request.urlopen(health_url, timeout=2) as response:
                        body = json.loads(response.read())
                    if body.get("ready"):
                        cold_start_s = time.perf_counter() - started
                        break
                except Exception:  # noqa: BLE001 - server not up yet
                    time.sleep(0.05)
            if cold_start_s is None:
                raise RuntimeError(f"uvicorn did not become ready within {startup_timeout_s}s")

            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10.0) as client:
                def call() -> dict:
                    response = client.post("/v1/repair", json=payload)
                    response.raise_for_status()
                    return response.json()

                _warmup(call, warmup)
                levels = [
                    _measure(requests, concurrency, call, lambda body: body["decision"])
                    for concurrency in concurrency_levels
                ]
            return {
                "cold_start_s": round(cold_start_s, 3),
                "cold_start_definition": (
                    "uvicorn process spawn -> first /healthz with ready=true "
                    "(includes interpreter start, imports, ruleset load)"
                ),
                "uvicorn_workers": workers,
                "port": port,
                "warmup_requests": warmup,
                "levels": levels,
            }
        finally:
            # ``uvicorn --workers N`` spawns child processes; on Windows a plain
            # ``terminate()`` leaves the workers alive and holding the listening socket.
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            else:
                process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the ToolGuard repair service")
    parser.add_argument("--mode", choices=["inproc", "http", "both"], default="both")
    parser.add_argument("--ruleset", default=DEFAULT_RULESET)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--concurrency", default="1,4,16", help="comma-separated levels")
    parser.add_argument("--requests", type=int, default=2000, help="requests per level")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--http-workers",
        default="1",
        help="comma-separated uvicorn worker counts for http mode (e.g. 1,2,4)",
    )
    args = parser.parse_args()

    ruleset_path = Path(args.ruleset)
    if not ruleset_path.is_file():
        print(f"ruleset not found: {ruleset_path}; run scripts/build_toolguard_ruleset.py", file=sys.stderr)
        return 2
    concurrency_levels = [int(level) for level in args.concurrency.split(",") if level.strip()]
    http_workers = [int(value) for value in args.http_workers.split(",") if value.strip()]
    payload = dict(DEFAULT_PAYLOAD)

    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requests_per_level": args.requests,
        "concurrency_levels": concurrency_levels,
        "payload": payload,
        "ruleset_path": str(ruleset_path),
        "ruleset_bytes": ruleset_path.stat().st_size,
        "ruleset_version": _read_version(ruleset_path),
        "environment": _environment(),
        "runs": {},
    }
    if args.mode in ("inproc", "both"):
        print("running inproc mode ...", file=sys.stderr)
        report["runs"]["inproc"] = run_inproc(
            ruleset_path, concurrency_levels, args.requests, payload, args.warmup
        )
    if args.mode in ("http", "both"):
        report["runs"]["http"] = []
        for index, workers in enumerate(http_workers):
            print(f"running http mode (workers={workers}) ...", file=sys.stderr)
            result = run_http(
                ruleset_path,
                concurrency_levels,
                args.requests,
                payload,
                args.warmup,
                port=args.port + index,
                workers=workers,
            )
            result["workers"] = workers
            report["runs"]["http"].append(result)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
