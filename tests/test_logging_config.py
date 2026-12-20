"""Offline unit tests for structured Cloud Logging and Cloud Run file-log defaults."""

import json
import logging

from src.utils.logging_config import _GcpJsonFormatter, setup_logging


def test_gcp_json_formatter_includes_severity_location_and_exception():
    formatter = _GcpJsonFormatter()
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        record = logging.LogRecord(
            name="eeg_agent.web",
            level=logging.ERROR,
            pathname="/app/src/web/server.py",
            lineno=123,
            msg="Run %s failed",
            args=("run_1",),
            exc_info=sys.exc_info(),
            func="run_execution_loop",
        )
    record.run_id = "run_1"
    line = formatter.format(record)
    assert "\n" not in line
    payload = json.loads(line)
    assert payload["severity"] == "ERROR"
    assert "Run run_1 failed" in payload["message"]
    assert "RuntimeError: boom" in payload["message"]
    assert payload["run_id"] == "run_1"
    assert payload["logging.googleapis.com/sourceLocation"]["line"] == 123


def test_setup_logging_cloud_run_defaults_off_file_and_json_on(monkeypatch):
    root = logging.getLogger()
    orig_handlers = list(root.handlers)
    orig_level = root.level
    try:
        for h in list(root.handlers):
            root.removeHandler(h)
        monkeypatch.setenv("K_SERVICE", "eeg-agent-dev")
        monkeypatch.delenv("LOG_TO_FILE", raising=False)
        monkeypatch.delenv("STRUCTURED_JSON_LOGS", raising=False)
        setup_logging()
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, _GcpJsonFormatter)
    finally:
        for h in list(root.handlers):
            root.removeHandler(h)
        for h in orig_handlers:
            root.addHandler(h)
        root.setLevel(orig_level)
