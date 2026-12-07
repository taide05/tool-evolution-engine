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
    log_file: Path | None = None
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
            log_file=_optional_path(source.get("TOOLGUARD_LOG_FILE")),
            rate_limit_per_minute=rate_limit_per_minute,
        )


def _optional_path(raw: str | None) -> Path | None:
    return Path(raw) if raw else None


def _stderr_handler() -> logging.StreamHandler:
    return logging.StreamHandler(sys.stderr)


def _file_handler(log_file: Path) -> logging.FileHandler:
    log_file.parent.mkdir(parents=True, exist_ok=True)  # ok for a nested audit-log path
    handler = logging.FileHandler(log_file.resolve(), mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    return handler


def configure_logging(
    level: str = DEFAULT_LOG_LEVEL, log_file: Path | None = None
) -> logging.Logger:
    """Send one JSON line per event to stderr; when ``log_file`` is set, append it there too.

    The stderr handler is always present (behaviour is unchanged when ``log_file`` is
    None); the file handler is appended once and never truncates the file.
    """
    logger = logging.getLogger("toolguard.service")
    has_stderr = any(
        isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )
    if not has_stderr:
        stderr_handler = _stderr_handler()
        stderr_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(stderr_handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if log_file is not None:
        absolute = Path(log_file).resolve()
        attached = any(
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename) == absolute
            for handler in logger.handlers
        )
        if not attached:
            logger.addHandler(_file_handler(absolute))
    return logger
