"""Audit-log file sink contract (Phase 4, P1).

The logger keeps writing one JSON line per event to stderr; when ``TOOLGUARD_LOG_FILE`` is
set the same lines are appended to that file (parent directories created, never truncated).
Both tests go through the public ``configure_logging`` seam plus a real ``repair`` event.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from tool_evolution.toolguard.service.config import ServiceConfig, configure_logging

from ._results import repaired_result


def _detach_file_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()


def test_configure_logging_writes_json_lines_to_file(tmp_path: Path, make_service, repair_request) -> None:
    log_path = tmp_path / "nested" / "logs" / "service.jsonl"
    logger = configure_logging("INFO", log_file=log_path)
    try:
        service = make_service(repair_fn=lambda call, ruleset: repaired_result())
        response = service.repair(repair_request)
    finally:
        _detach_file_handlers(logger)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "repair"
    assert payload["request_id"] == response.request_id
    assert payload["decision"] == "repaired"


def test_configure_logging_without_file_keeps_stderr_only() -> None:
    logger = configure_logging("INFO")
    file_handlers = [handler for handler in logger.handlers if isinstance(handler, logging.FileHandler)]
    stderr_handlers = [
        handler
        for handler in logger.handlers
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
    ]
    assert file_handlers == []
    assert stderr_handlers


def test_configure_logging_appends_and_keeps_stderr(tmp_path: Path, make_service, repair_request) -> None:
    log_path = tmp_path / "service.jsonl"
    log_path.write_text('{"event": "pre-existing"}\n', encoding="utf-8")
    logger = configure_logging("INFO", log_file=log_path)
    try:
        service = make_service(repair_fn=lambda call, ruleset: repaired_result())
        service.repair(repair_request)
        service.repair(repair_request)
        logger = configure_logging("INFO", log_file=log_path)  # idempotent reconfigure
        # a second configure_logging call must not duplicate the file handler
        assert len([h for h in logger.handlers if isinstance(h, logging.FileHandler)]) == 1
        service.repair(repair_request)
    finally:
        _detach_file_handlers(logger)

    payloads = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    # append, never truncate: the pre-existing line survives
    assert payloads[0]["event"] == "pre-existing"
    assert [payload["event"] for payload in payloads[1:]] == ["repair", "repair", "repair"]


def test_config_parses_log_file_from_env() -> None:
    expected = Path("var") / "log" / "toolguard.jsonl"
    config = ServiceConfig.from_env({"TOOLGUARD_LOG_FILE": str(expected)})
    assert config.log_file == expected


def test_config_log_file_defaults_to_none() -> None:
    assert ServiceConfig.from_env({}).log_file is None
