"""Configuration for the ToolGuard online service.

Deliberately independent from the legacy ``TOOLEVO_``-prefixed settings of
``tool_evolution.utils.config``: the service only needs a ruleset path, an optional API
key, a repair timeout, a worker count, a log level and a per-client HTTP rate limit.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_RULESET_PATH = "data/toolguard_ruleset.json"
DEFAULT_REPAIR_TIMEOUT_MS = 2000
DEFAULT_WORKERS = 4
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_RATE_LIMIT_PER_MINUTE = 0
SERVICE_NAME = "toolguard-service"
SERVICE_VERSION = "0.1.0"
LOG_FORMAT = "%(message)s"


@dataclass(frozen=True)
class ServiceConfig:
    ruleset_path: Path = Path(DEFAULT_RULESET_PATH)
    api_key: str | None = None
    repair_timeout_ms: int = DEFAULT_REPAIR_TIMEOUT_MS
    workers: int = DEFAULT_WORKERS
    log_level: str = DEFAULT_LOG_LEVEL
    rate_limit_per_minute: int = DEFAULT_RATE_LIMIT_PER_MINUTE

    def __post_init__(self) -> None:
        if self.repair_timeout_ms <= 0:
            raise ValueError("repair_timeout_ms must be positive")
        if self.workers <= 0:
            raise ValueError("workers must be positive")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ServiceConfig":
        source = os.environ if env is None else env
        raw_timeout = source.get("TOOLGUARD_REPAIR_TIMEOUT_MS", str(DEFAULT_REPAIR_TIMEOUT_MS))
        raw_workers = source.get("TOOLGUARD_WORKERS", str(DEFAULT_WORKERS))
        raw_rate = source.get(
            "TOOLGUARD_RATE_LIMIT_PER_MINUTE", str(DEFAULT_RATE_LIMIT_PER_MINUTE)
        )
        try:
            timeout_ms = int(raw_timeout)
        except ValueError as exc:
            raise ValueError(
                f"TOOLGUARD_REPAIR_TIMEOUT_MS must be an integer, got {raw_timeout!r}"
            ) from exc
        try:
            workers = int(raw_workers)
        except ValueError as exc:
            raise ValueError(f"TOOLGUARD_WORKERS must be an integer, got {raw_workers!r}") from exc
        try:
            rate_limit_per_minute = int(raw_rate)
        except ValueError as exc:
            raise ValueError(
                f"TOOLGUARD_RATE_LIMIT_PER_MINUTE must be an integer, got {raw_rate!r}"
            ) from exc
        return cls(
            ruleset_path=Path(source.get("TOOLGUARD_RULESET_PATH", DEFAULT_RULESET_PATH)),
            api_key=source.get("TOOLGUARD_SERVICE_KEY") or None,
            repair_timeout_ms=timeout_ms,
            workers=workers,
            log_level=source.get("TOOLGUARD_LOG_LEVEL", DEFAULT_LOG_LEVEL).upper(),
            rate_limit_per_minute=rate_limit_per_minute,
        )


def configure_logging(level: str = DEFAULT_LOG_LEVEL) -> logging.Logger:
    """Send one JSON line per event to stderr (request logs are INFO)."""
    logger = logging.getLogger("toolguard.service")
    if not any(isinstance(handler, logging.StreamHandler) for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
