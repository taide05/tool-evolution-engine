"""Shared fixtures for the ToolGuard online-service tests.

The fixtures build a *tiny* in-memory RuleSet (two functions) so the tests are offline,
fast and independent of the 1.9 MB production ruleset / 39 MB recorded-call fixture.
``repair_fn`` is injectable on ToolGuardService; the stubs here are the seam used to
test fail-open / timeout / decision mapping without the real engine.

Only the public seams are exercised: RuleSet, ToolGuardService, HTTP API and MCP tools.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tool_evolution.toolguard.extractors import ExtractorMap
from tool_evolution.toolguard.memory import SuccessMemory
from tool_evolution.toolguard.records import FunctionSchema
from tool_evolution.toolguard.service.config import ServiceConfig
from tool_evolution.toolguard.service.models import RepairRequest
from tool_evolution.toolguard.service.ruleset import RuleSet
from tool_evolution.toolguard.service.service import ToolGuardService

BUILT_AT = "2026-12-06T00:00:00+00:00"
_UNSET = object()

WEATHER_SCHEMA = FunctionSchema(
    name="get_weather",
    properties={
        "city": {"type": "string", "description": "City name"},
        "units": {"type": "string", "description": "metric or imperial"},
    },
    required=("city",),
)
STOCK_SCHEMA = FunctionSchema(
    name="get_stock_price",
    properties={
        "ticker": {"type": "string", "description": "Ticker symbol"},
        "currency": {"type": "string", "description": "ISO currency", "example_value": "USD"},
    },
    required=("ticker",),
)


def make_ruleset(*, built_at: str = BUILT_AT, units_metric_count: int = 3) -> RuleSet:
    """Tiny deterministic ruleset used as the service fixture."""
    memory = SuccessMemory(
        by_task_function={
            ("", "task-1", "get_weather"): [{"city": "Paris", "units": "metric"}],
        },
        by_function_param={
            ("get_weather", "units"): Counter({"metric": units_metric_count, "imperial": 1}),
            ("get_stock_price", "currency"): Counter({"USD": 3}),
        },
        successful_calls=2,
    )
    extractors = ExtractorMap(
        by_param={"city": "quoted"},
        support={"city": {"quoted": 1.0, "numbers": 0.2}},
    )
    return RuleSet.create(
        {"get_weather": WEATHER_SCHEMA, "get_stock_price": STOCK_SCHEMA},
        memory=memory,
        extractors=extractors,
        built_at=built_at,
        source={"calls": "fixture", "queries": "fixture", "calls_count": 3, "train_models": "all"},
    )


@pytest.fixture()
def ruleset_factory():
    """Factory so tests can create rulesets that differ (e.g. new version on reload)."""
    return make_ruleset


@pytest.fixture()
def ruleset() -> RuleSet:
    return make_ruleset()


@pytest.fixture()
def repair_request() -> RepairRequest:
    return RepairRequest(
        tool_name="get_weather",
        arguments={"city": "Paris"},
        error="missing required parameter 'units'",
    )


@pytest.fixture()
def make_service(ruleset):
    """Build a ToolGuardService with the fixture ruleset and optional stub repair_fn.

    ``ruleset_override=None`` creates a not-ready service; an explicit loader/ruleset_path
    lets tests exercise ``reload()`` from a real file.
    """
    services: list[ToolGuardService] = []

    def _make(
        *,
        repair_fn=None,
        timeout_ms: int = 500,
        workers: int = 2,
        ruleset_override=_UNSET,
        loader=None,
        api_key: str | None = None,
        ruleset_path: str | None = None,
        metrics=None,
        rate_limit: int = 0,
    ) -> ToolGuardService:
        active = ruleset if ruleset_override is _UNSET else ruleset_override
        config = ServiceConfig(
            ruleset_path=Path(ruleset_path or "does-not-exist.json"),
            api_key=api_key,
            repair_timeout_ms=timeout_ms,
            workers=workers,
            log_level="INFO",
            rate_limit_per_minute=rate_limit,
        )
        kwargs: dict = {"repair_fn": repair_fn, "config": config}
        if loader is not None:
            kwargs["ruleset_loader"] = loader
        if metrics is not None:
            kwargs["metrics"] = metrics
        service = ToolGuardService(active, **kwargs)
        services.append(service)
        return service

    yield _make
    for service in services:
        service.shutdown()


@pytest.fixture()
def service_with_ruleset_file(make_service, ruleset_factory, tmp_path: Path):
    """Build a service that reloads from a real ruleset file on disk.

    ``dump=False`` writes a corrupt file instead (reload-failure tests).  Returns
    ``(service, path)`` so tests can replace the file and call ``reload()``.
    """
    counter = {"n": 0}

    def _make(ruleset=None, *, built_at: str = BUILT_AT, dump: bool = True, **service_kwargs):
        active = ruleset if ruleset is not None else ruleset_factory(built_at=built_at)
        counter["n"] += 1
        path = tmp_path / f"ruleset_{counter['n']}.json"
        if dump:
            active.dump(path)
        else:
            path.write_text("{not json", encoding="utf-8")
        service = make_service(
            ruleset_override=active, ruleset_path=str(path), **service_kwargs
        )
        return service, path

    return _make
