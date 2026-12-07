"""Minimal thread-safe Prometheus text metrics (no extra dependency).

Only the four metrics the service promises are implemented; the text exposition format is
hand-written (``text/plain; version=0.0.4``):

* ``toolguard_service_repair_requests_total{decision}`` — counter
* ``toolguard_service_repair_latency_seconds`` — histogram (fixed buckets)
* ``toolguard_service_ruleset_reload_total{result}`` — counter
* ``toolguard_service_rate_limited_total`` — counter (HTTP 429s; Phase 1)
* ``toolguard_service_ruleset_info{version}`` — gauge (value 1 when a ruleset is loaded)
"""

from __future__ import annotations

import threading
from collections import Counter

BUCKETS: tuple[float, ...] = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class Metrics:
    """Request/reload counters and a repair-latency histogram, guarded by one lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._repair_decisions: Counter[str] = Counter()
        self._latency_buckets: dict[float, int] = {bucket: 0 for bucket in BUCKETS}
        self._latency_sum = 0.0
        self._latency_count = 0
        self._reload_results: Counter[str] = Counter()
        self._ruleset_version: str | None = None
        self._rate_limited = 0

    def record_repair(self, decision: str, latency_seconds: float) -> None:
        with self._lock:
            self._repair_decisions[decision] += 1
            self._latency_sum += latency_seconds
            self._latency_count += 1
            for bucket in BUCKETS:
                if latency_seconds <= bucket:
                    self._latency_buckets[bucket] += 1

    def record_reload(self, result: str) -> None:
        with self._lock:
            self._reload_results[result] += 1

    def record_rate_limited(self) -> None:
        with self._lock:
            self._rate_limited += 1

    def set_ruleset_version(self, version: str | None) -> None:
        with self._lock:
            self._ruleset_version = version

    def snapshot(self) -> dict:
        """Plain-data view for tests and the bench script (not part of the HTTP contract)."""
        with self._lock:
            return {
                "repair_decisions": dict(self._repair_decisions),
                "latency_buckets": dict(self._latency_buckets),
                "latency_sum_seconds": self._latency_sum,
                "latency_count": self._latency_count,
                "reload_results": dict(self._reload_results),
                "rate_limited_total": self._rate_limited,
                "ruleset_version": self._ruleset_version,
            }

    def render_prometheus(self) -> str:
        with self._lock:
            decisions = dict(self._repair_decisions)
            buckets = dict(self._latency_buckets)
            latency_sum = self._latency_sum
            latency_count = self._latency_count
            reloads = dict(self._reload_results)
            rate_limited = self._rate_limited
            version = self._ruleset_version

        lines: list[str] = []
        lines.append("# HELP toolguard_service_repair_requests_total Repair requests by decision.")
        lines.append("# TYPE toolguard_service_repair_requests_total counter")
        for decision in sorted(decisions):
            label = _escape_label(decision)
            lines.append(
                f'toolguard_service_repair_requests_total{{decision="{label}"}} {decisions[decision]}'
            )

        lines.append("# HELP toolguard_service_repair_latency_seconds Repair latency in seconds.")
        lines.append("# TYPE toolguard_service_repair_latency_seconds histogram")
        for bucket in BUCKETS:
            lines.append(
                f'toolguard_service_repair_latency_seconds_bucket{{le="{bucket:g}"}} '
                f"{buckets[bucket]}"
            )
        lines.append(
            f'toolguard_service_repair_latency_seconds_bucket{{le="+Inf"}} {latency_count}'
        )
        lines.append(f"toolguard_service_repair_latency_seconds_sum {latency_sum:.6f}")
        lines.append(f"toolguard_service_repair_latency_seconds_count {latency_count}")

        lines.append("# HELP toolguard_service_ruleset_reload_total Ruleset reloads by result.")
        lines.append("# TYPE toolguard_service_ruleset_reload_total counter")
        for result in sorted(reloads):
            label = _escape_label(result)
            lines.append(
                f'toolguard_service_ruleset_reload_total{{result="{label}"}} {reloads[result]}'
            )

        lines.append(
            "# HELP toolguard_service_rate_limited_total HTTP requests rejected by rate limiting."
        )
        lines.append("# TYPE toolguard_service_rate_limited_total counter")
        lines.append(f"toolguard_service_rate_limited_total {rate_limited}")

        lines.append("# HELP toolguard_service_ruleset_info Active ruleset version (value 1).")
        lines.append("# TYPE toolguard_service_ruleset_info gauge")
        if version is None:
            lines.append('toolguard_service_ruleset_info{version="unknown"} 0')
        else:
            lines.append(f'toolguard_service_ruleset_info{{version="{_escape_label(version)}"}} 1')
        return "\n".join(lines) + "\n"
