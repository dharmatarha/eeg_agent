import json
import os
import sys
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler


class _GcpJsonFormatter(logging.Formatter):
    """Single-line JSON formatter compatible with Google Cloud Logging."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            if exc_text:
                message = f"{message}\n{exc_text}"
        elif record.exc_text:
            message = f"{message}\n{record.exc_text}"

        payload = {
            "severity": record.levelname,
            "message": message,
            "logger": record.name,
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "logging.googleapis.com/sourceLocation": {
                "file": record.filename,
                "line": record.lineno,
                "function": record.funcName,
            },
        }
        run_id = getattr(record, "run_id", None)
        if run_id:
            payload["run_id"] = str(run_id)
        return json.dumps(payload, ensure_ascii=False)


def _is_truthy(raw: str) -> bool:
    return raw.strip().lower() in ("true", "1", "yes", "on")


def setup_logging():
    """
    Initializes the root logger with a standardized configuration:
    - Log Level is read from environment variable LOG_LEVEL (default: INFO)
    - Console Output is written to stdout (JSON when STRUCTURED_JSON_LOGS=true or K_SERVICE is set)
    - Optional File Output is written to logs/eeg_agent.log (default: True locally, False on Cloud Run)
    """
    log_level_str = os.environ.get("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)
    on_cloud_run = bool(os.environ.get("K_SERVICE", "").strip())

    # Standard format for all application logs
    log_format = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    structured_env = os.environ.get("STRUCTURED_JSON_LOGS")
    use_json = _is_truthy(structured_env) if structured_env is not None else on_cloud_run

    handlers = []

    # 1. Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    if use_json:
        console_handler.setFormatter(_GcpJsonFormatter())
    else:
        console_handler.setFormatter(logging.Formatter(log_format, date_format))
    handlers.append(console_handler)

    # 2. Rotating File Handler
    log_to_file_env = os.environ.get("LOG_TO_FILE")
    if log_to_file_env is None:
        log_to_file = not on_cloud_run
    else:
        log_to_file = _is_truthy(log_to_file_env)

    if log_to_file:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        logs_dir = os.path.join(project_root, "logs")
        os.makedirs(logs_dir, exist_ok=True)
        log_file_path = os.path.join(logs_dir, "eeg_agent.log")

        file_handler = RotatingFileHandler(
            log_file_path,
            maxBytes=10 * 1024 * 1024,  # 10 MB max size per log file
            backupCount=5,              # Keep up to 5 rotated log files
            encoding="utf-8",
        )
        file_handler.setFormatter(logging.Formatter(log_format, date_format))
        handlers.append(file_handler)

    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format=log_format,
        datefmt=date_format,
        handlers=handlers,
    )

    # Suppress verbose third-party logging unless in DEBUG mode
    if log_level > logging.DEBUG:
        noisy_loggers = [
            "urllib3",
            "websocket",
            "chromadb",
            "httpcore",
            "httpx",
            "openai",
            "langchain",
            "langchain_core",
            "sentence_transformers",
        ]
        for logger_name in noisy_loggers:
            logging.getLogger(logger_name).setLevel(logging.WARNING)

    logging.getLogger("eeg_agent").info("Logging system initialized (Level: %s).", log_level_str)
