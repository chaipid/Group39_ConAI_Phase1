"""Runtime settings, read from environment variables (optionally via a .env file).

Secrets (the optional LLM API key) are only ever read from the environment and
are never written to logs or transcripts.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent

MAX_INPUT_CHARS = 500   # longer messages are refused before parsing: a cheap guard against abuse and runaway input
NOTIFY_MODES = ("simulate", "unavailable")
INTENT_MODES = ("builtin", "hybrid", "llm_first", "llm_only")
MIN_LLM_TIMEOUT, MAX_LLM_TIMEOUT = 1.0, 300.0   # below 1 s no model could answer; above 5 min a hang would look like a freeze


class ConfigError(ValueError):
    """Raised when an environment setting has an unusable value."""


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines from ``path`` without overriding real environment variables."""
    if not path.is_file():
        return
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:   # fail loudly with the line number rather than silently ignoring a typo in the settings file
            raise ConfigError(f"{path.name} line {line_no}: expected KEY=VALUE")
        key, _, value = line.partition("=")
        # setdefault: a variable already set in the shell wins over the file, so a one-off override needs no file edit.
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    db_path: Path
    log_path: Path
    notify_mode: str = "simulate"
    llm_base_url: str = ""
    llm_model: str = ""
    llm_allowed_hosts: tuple[str, ...] = field(default_factory=tuple)
    # A cold local model can take over a minute to answer its first request; the default suits a warm one.
    llm_timeout_seconds: float = 8.0
    # In llm_only, a model is authoritative; without one the turn is clarified.
    intent_mode: str = "llm_only"
    # repr=False keeps the key out of accidental log/debug output.
    llm_api_key: str = field(default="", repr=False)

    @property
    def llm_enabled(self) -> bool:
        # A model counts as configured only when both the address and the model name are given.
        return bool(self.llm_base_url and self.llm_model)


def load_settings(env_file: Path | None = None) -> Settings:
    """Build Settings from the environment, validating values that would fail later.

    Every setting has a default, so the program starts with no .env at all; a bad value stops it at start-up with a clear
    message instead of failing in the middle of a conversation.
    """
    load_env_file(env_file if env_file is not None else PROJECT_ROOT / ".env")

    notify_mode = os.environ.get("CUSTODY_NOTIFY_MODE", "simulate").strip().lower()
    if notify_mode not in NOTIFY_MODES:
        raise ConfigError(
            f"CUSTODY_NOTIFY_MODE must be one of {NOTIFY_MODES}, got {notify_mode!r}"
        )

    intent_mode = os.environ.get("CUSTODY_INTENT_MODE", "llm_only").strip().lower()
    if intent_mode not in INTENT_MODES:
        raise ConfigError(f"CUSTODY_INTENT_MODE must be one of {INTENT_MODES}, got {intent_mode!r}")

    raw_timeout = os.environ.get("CUSTODY_LLM_TIMEOUT_SECONDS", "8").strip()
    try:
        timeout = float(raw_timeout)
    except ValueError:
        raise ConfigError(f"CUSTODY_LLM_TIMEOUT_SECONDS must be a number, got {raw_timeout!r}") from None
    if not MIN_LLM_TIMEOUT <= timeout <= MAX_LLM_TIMEOUT:
        raise ConfigError(f"CUSTODY_LLM_TIMEOUT_SECONDS must be between {MIN_LLM_TIMEOUT} and {MAX_LLM_TIMEOUT}")

    # Lower-cased and trimmed so the allowlist comparison in the LLM client is exact.
    hosts = tuple(
        h.strip().lower()
        for h in os.environ.get("CUSTODY_LLM_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    )
    return Settings(
        db_path=Path(os.environ.get("CUSTODY_DB_PATH", PROJECT_ROOT / "data" / "custody.db")),
        log_path=Path(os.environ.get("CUSTODY_LOG_PATH", PROJECT_ROOT / "logs" / "custody_assistant.log")),
        notify_mode=notify_mode,
        llm_base_url=os.environ.get("CUSTODY_LLM_BASE_URL", "").strip(),
        llm_model=os.environ.get("CUSTODY_LLM_MODEL", "").strip(),
        llm_allowed_hosts=hosts,
        llm_timeout_seconds=timeout,
        intent_mode=intent_mode,
        llm_api_key=os.environ.get("CUSTODY_LLM_API_KEY", "").strip(),
    )
