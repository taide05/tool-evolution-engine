"""The deep module of the online service: ``ToolGuardService``.

One ``repair()`` call hides the repair engine, the ruleset snapshot, fail-open error
handling, a timeout, request ids, latency accounting, metrics and structured logging.
The HTTP and MCP adapters only translate protocol <-> Pydantic models; deleting this
module would force both callers to re-implement the whole contract (the module is deep,
not a pass-through).

Semantics
---------
* **fail-open**: any internal exception or timeout returns ``decision="error"`` with
  ``repaired=False``; the service never fabricates a repair and never raises at the seam.
* **not ready**: a missing/unusable ruleset does not stop the process; ``health()`` reports
  ``degraded`` and repairs return ``decision="not_ready"`` until a reload succeeds.
* **hot reload**: ``reload()`` builds a new ``RuleSet`` and swaps the attribute atomically;
  a failed reload keeps the previous ruleset.  Each request snapshots the ruleset once.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from ..engine import repair_failure
from ..records import ToolCall
from ..rules import RepairResult
from .config import SERVICE_VERSION, ServiceConfig
from .metrics import Metrics
from .models import HealthStatus, ReloadResult, RepairRequest, RepairResponse
from .ruleset import RuleSet

RepairFn = Callable[[ToolCall, RuleSet], RepairResult]
RulesetLoader = Callable[[], RuleSet]

_LOGGER = logging.getLogger("toolguard.service")


def _emit(logger: logging.Logger, fields: dict, level: int = logging.INFO) -> None:
    logger.log(level, json.dumps(fields, ensure_ascii=False, sort_keys=True))


def default_repair_fn(call: ToolCall, ruleset: RuleSet) -> RepairResult:
    """The production repair path: main-branch ``repair_failure`` with the loaded ruleset.

    No ``successful_arguments`` are passed: the online service has no test-fold oracle and
    must not pretend a schema-invalid proposal is a repair.
    """
    return repair_failure(call, ruleset.schemas, ruleset.memory, ruleset.extractors)


def _decision_for(result: RepairResult) -> str:
    if result.repairable:
        return "repaired"
    if result.proposed:
        return "rejected"
    return "no_repair"


class ToolGuardService:
    """Repair-as-a-service core: fail-open, hot-reloadable, observable."""

    def __init__(
        self,
        ruleset: RuleSet | None = None,
        config: ServiceConfig | None = None,
        *,
        repair_fn: RepairFn | None = None,
        ruleset_loader: RulesetLoader | None = None,
        metrics: Metrics | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config or ServiceConfig()
        self._ruleset = ruleset
        self._repair_fn: RepairFn = repair_fn or default_repair_fn
        self._ruleset_loader: RulesetLoader = (
            ruleset_loader
            if ruleset_loader is not None
            else (lambda: RuleSet.load(self.config.ruleset_path))
        )
        self.metrics = metrics or Metrics()
        self._logger = logger or _LOGGER
        self._reload_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=self.config.workers, thread_name_prefix="toolguard-repair"
        )
        self._started_at = time.monotonic()
        self.metrics.set_ruleset_version(self._ruleset.version if self._ruleset else None)

    # -- construction -------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: ServiceConfig | None = None,
        *,
        repair_fn: RepairFn | None = None,
        metrics: Metrics | None = None,
        logger: logging.Logger | None = None,
    ) -> "ToolGuardService":
        """Build the service from config, loading the ruleset fail-open.

        A missing/corrupt ruleset at startup is *not* fatal: the process starts, healthz
        reports ``degraded`` and a later reload can pick up a fixed artifact.
        """
        config = config or ServiceConfig.from_env()
        log = logger or _LOGGER
        ruleset: RuleSet | None = None
        try:
            ruleset = RuleSet.load(config.ruleset_path)
        except Exception as exc:  # noqa: BLE001 - startup must not die on a bad artifact
            _emit(
                log,
                {
                    "event": "startup",
                    "result": "ruleset_unavailable",
                    "ruleset_path": str(config.ruleset_path),
                    "error": f"{type(exc).__name__}: {exc}",
                },
                logging.WARNING,
            )
        return cls(
            ruleset,
            config,
            repair_fn=repair_fn,
            metrics=metrics,
            logger=logger,
        )

    # -- repair -------------------------------------------------------------
    def repair(self, request: RepairRequest, deadline: float | None = None) -> RepairResponse:
        """Return a deterministic repair proposal, or an explicit fail-open decision.

        ``deadline`` is an optional absolute ``time.monotonic()`` instant; the effective
        timeout is the smaller of the configured timeout and the remaining time.
        """
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        ruleset = self._ruleset  # snapshot once; reload() swaps the attribute atomically
        if ruleset is None:
            return self._finalise(
                RepairResponse(
                    request_id=request_id,
                    decision="not_ready",
                    repaired=False,
                    reason="ruleset_unavailable",
                    ruleset_version=None,
                ),
                started,
                request,
            )

        call = ToolCall(
            trace_id=request_id,
            method="service",
            model="service",
            strategy="service",
            group="",
            query_id=request.task_id,
            try_index=0,
            step=0,
            tool_name=request.tool_name,
            arguments=dict(request.arguments),
            error=request.error,
            recorded_ok=False,
            available_tools=list(request.available_tools),
            valid_data=False,
            query=request.query,
        )
        timeout_s = self._timeout_seconds(deadline)
        if timeout_s <= 0:
            return self._finalise(
                self._error_response(request_id, ruleset, "timeout"), started, request
            )
        try:
            future = self._executor.submit(self._repair_fn, call, ruleset)
            result = future.result(timeout=timeout_s)
        except TimeoutError:
            if future.done():  # the repair raised TimeoutError itself -> internal error
                reason = "fail_open:internal_error:TimeoutError"
            else:  # our deadline fired; the worker thread keeps running, result discarded
                reason = "timeout"
            response = self._error_response(request_id, ruleset, reason)
        except Exception as exc:  # noqa: BLE001 - fail-open contract
            response = self._error_response(
                request_id, ruleset, f"fail_open:internal_error:{type(exc).__name__}"
            )
        else:
            response = self._map_result(request_id, ruleset, result)
        return self._finalise(response, started, request)

    def _timeout_seconds(self, deadline: float | None) -> float:
        configured = self.config.repair_timeout_ms / 1000.0
        if deadline is None:
            return configured
        return min(configured, max(0.0, deadline - time.monotonic()))

    def _map_result(self, request_id: str, ruleset: RuleSet, result: RepairResult) -> RepairResponse:
        decision = _decision_for(result)
        repaired = decision == "repaired"
        return RepairResponse(
            request_id=request_id,
            decision=decision,
            repaired=repaired,
            function_name=result.function_name if repaired else None,
            arguments=dict(result.arguments) if repaired and result.arguments is not None else None,
            rules=list(result.rules),
            schema_valid=bool(result.schema_valid),
            reason=result.reason,
            ruleset_version=ruleset.version,
        )

    def _error_response(self, request_id: str, ruleset: RuleSet, reason: str) -> RepairResponse:
        return RepairResponse(
            request_id=request_id,
            decision="error",
            repaired=False,
            reason=reason,
            ruleset_version=ruleset.version if ruleset is not None else None,
        )

    def _finalise(
        self, response: RepairResponse, started: float, request: RepairRequest
    ) -> RepairResponse:
        response.latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self.metrics.record_repair(response.decision, response.latency_ms / 1000.0)
        self._log(
            {
                "event": "repair",
                "request_id": response.request_id,
                "tool": request.tool_name,
                "decision": response.decision,
                "rules": list(response.rules),
                "latency_ms": response.latency_ms,
                "ruleset_version": response.ruleset_version,
            }
        )
        return response

    # -- reload -------------------------------------------------------------
    def reload(self) -> ReloadResult:
        """Rebuild the ruleset and swap it atomically; failures keep the old ruleset."""
        with self._reload_lock:
            try:
                new_ruleset = self._ruleset_loader()
            except Exception as exc:  # noqa: BLE001 - reload must not take the service down
                self.metrics.record_reload("error")
                self._log(
                    {
                        "event": "reload",
                        "result": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "ruleset_version": self._ruleset.version if self._ruleset else None,
                    }
                )
                return ReloadResult(
                    reloaded=False,
                    ruleset_version=self._ruleset.version if self._ruleset else None,
                    error=f"{type(exc).__name__}: {exc}",
                )
            self._ruleset = new_ruleset  # CPython attribute assignment is atomic
            self.metrics.record_reload("ok")
            self.metrics.set_ruleset_version(new_ruleset.version)
            self._log(
                {
                    "event": "reload",
                    "result": "ok",
                    "ruleset_version": new_ruleset.version,
                }
            )
            return ReloadResult(reloaded=True, ruleset_version=new_ruleset.version)

    # -- observability ------------------------------------------------------
    def health(self) -> HealthStatus:
        ready = self._ruleset is not None
        return HealthStatus(
            status="ok" if ready else "degraded",
            ready=ready,
            ruleset_version=self._ruleset.version if self._ruleset else None,
            uptime_s=round(time.monotonic() - self._started_at, 3),
            service_version=SERVICE_VERSION,
        )

    def _log(self, fields: dict) -> None:
        _emit(self._logger, fields)

    # -- lifecycle ----------------------------------------------------------
    def shutdown(self) -> None:
        """Stop accepting repair work (used by tests and the entrypoints' lifespan)."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "ToolGuardService":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()
