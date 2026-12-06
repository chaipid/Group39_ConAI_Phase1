"""Structured (JSON-lines) logging.

Log records carry identifiers and outcomes (intent, tool status, reason code)
but never raw user text, custodian names, seal IDs or API keys.
"""

import json
import logging
from pathlib import Path

LOGGER_NAME = "custody_assistant"
# An allowlist of fields: only these structured values are ever written, so a stray ``extra=`` argument elsewhere
# cannot leak raw user text, names or seal IDs into the log.
_CONTEXT_FIELDS = (
    "session_id", "turn", "intent", "confidence", "source", "action",
    "status", "code", "sample_id", "request_id", "detail",
)


class JsonFormatter(logging.Formatter):
    """One JSON object per line, so the log can be filtered with ordinary tools (grep, jq) and replayed as evidence."""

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
    logger.propagate = False   # keep our records out of the root logger, which would print them to the terminal
    if logger.handlers:   # already configured (the CLI and the tests can both call this): do not add a second handler
        return logger
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(log_path, encoding="utf-8")
    except OSError:   # read-only folder, bad path, full disk: logging must never stop the assistant from starting
        handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger


def get_logger() -> logging.Logger:
    """The shared logger; modules call this instead of configuring logging themselves."""
    return logging.getLogger(LOGGER_NAME)
