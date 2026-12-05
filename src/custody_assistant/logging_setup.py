"""Structured (JSON-lines) logging.

Log records carry identifiers and outcomes (intent, tool status, reason code)
but never raw user text, custodian names, seal IDs or API keys.
"""

import json
import logging
from pathlib import Path

LOGGER_NAME = "custody_assistant"
_CONTEXT_FIELDS = (
    "session_id", "turn", "intent", "confidence", "source", "action",
    "status", "code", "sample_id", "request_id", "detail",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        for key in _CONTEXT_FIELDS:
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(log_path: Path, level: int = logging.INFO) -> logging.Logger:
    """Attach a JSON file handler once; fall back to stderr if the file is unwritable."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    if logger.handlers:
        return logger
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(log_path, encoding="utf-8")
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)
