"""LLM intent client used by the conversational intent modes.

Design constraints (why this is safe to leave switched on):
* Only the *masked* utterance is sent (``SAMPLEID``/``PERSON`` placeholders), so
  sample IDs, seal IDs and custodian names never leave the machine.
* The model may only choose an intent from a fixed allowlist; any other output
  is discarded. Entities always come from the local regex/gazetteer, never the LLM.
* The endpoint host must be listed in CUSTODY_LLM_ALLOWED_HOSTS, HTTPS is
  required (except loopback), and redirects are not followed.
* Any failure returns None; strict ``llm_only`` mode then asks for clarification and
  does not silently delegate intent selection to the built-in classifier.
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional, Sequence

from .config import ConfigError, Settings
from .logging_setup import get_logger

_log = get_logger()

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}   # plain http is acceptable only for a model running on this same machine
_MAX_RESPONSE_BYTES = 64 * 1024   # a label is a few characters; capping the read stops a misbehaving server from flooding memory

# The network call is passed in as a function so tests can substitute a fake model and no test ever needs a real server.
Transport = Callable[[str, dict, bytes, float], bytes]

# What each label means. A bare label name is ambiguous to a small model ("history" appears in both
# get_history and modify_history), so the prompt explains each one.
INTENT_GUIDE = {
    "register_sample": "the user wants to ADD a newly collected sample to the system",
    "transfer_custody": "the user wants to hand over / move custody of a sample to another person",
    "get_status": "the user asks WHERE a sample is, WHO holds it now, or what its current status is",
    "get_history": "the user wants to SEE or list past custody events of a sample (history, chain, paper trail, who handled/touched it); viewing only",
    "approve_request": "a supervisor approves a pending transfer request (e.g. request is approved, consent/fine by me/sign off)",
    "reject_request": "a supervisor rejects/declines/denies/refuses a pending transfer request (e.g. should not go ahead)",
    "list_pending": "the user asks which transfer requests are waiting for approval",
    "list_samples": "the user wants an overview of ALL samples, or all samples held by one person; not one specific sample",
    "modify_history": "the user asks to EDIT, DELETE, UNDO, OVERWRITE or BACKDATE records; never for merely viewing them",
    "help": "the user asks what the assistant can do or how to use it",
    "greeting": "a greeting such as hello",
    "goodbye": "a farewell or thanks that ends the conversation",
    "cancel": "the user abandons the current task (cancel, never mind, start over, drop this whole thing)",
    "out_of_scope": "anything unrelated to sample custody",
    "unclear": "gibberish, a stray word or file name, or too vague to tell what the user wants",
}
UNCLEAR = "unclear"  # lets the model abstain instead of being forced to pick an intent for junk


def build_system_prompt(allowed_intents: Sequence[str]) -> str:
    """The instruction sent with every message: the allowed labels with their meanings, and a one-label-only reply rule."""
    lines = [f"- {label}: {INTENT_GUIDE.get(label, label)}" for label in allowed_intents]
    return (
        "You classify messages sent to an archaeological sample chain-of-custody assistant. "
        "Placeholders such as SAMPLEID, SEALID, PERSON and REQNO stand for real values that were removed. "
        "Choose the single best label for the user's intent, judging by meaning, not by single words.\n"
        + "\n".join(lines)
        + "\nReply with exactly one label from the list and nothing else."
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so a request cannot be bounced to a host outside the allowlist."""

    def redirect_request(self, *args, **kwargs):
        return None


def _http_transport(url: str, headers: dict, body: bytes, timeout: float) -> bytes:
    """The real HTTP call (standard library only, so no extra package is needed to talk to Ollama)."""
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:  # noqa: S310 - URL validated in __init__
            return response.read(_MAX_RESPONSE_BYTES)
    except urllib.error.HTTPError as exc:
        exc.close()  # release the socket held by the error response before reporting the failure
        raise


def validate_endpoint(base_url: str, allowed_hosts: Sequence[str]) -> str:
    """Return the chat-completions URL, or raise ConfigError if the base URL is not allowed."""
    # This is the guard that decides where the (masked) text may be sent, so it runs once at start-up and fails loudly.
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("https", "http") or not host:
        raise ConfigError("CUSTODY_LLM_BASE_URL must be an http(s) URL with a host")
    if parsed.scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise ConfigError("CUSTODY_LLM_BASE_URL must use https unless the host is loopback")
    if host not in allowed_hosts:
        raise ConfigError(f"LLM host {host!r} is not in CUSTODY_LLM_ALLOWED_HOSTS")
    return base_url.rstrip("/") + "/chat/completions"


class LLMFallback:
    """Asks a language model for an intent label. It returns only a label or None; it never returns free text to the user."""

    def __init__(self, settings: Settings, transport: Optional[Transport] = None):
        self._url = validate_endpoint(settings.llm_base_url, settings.llm_allowed_hosts)
        self._model = settings.llm_model
        self._api_key = settings.llm_api_key
        self._timeout = settings.llm_timeout_seconds
        self._transport = transport or _http_transport

    def classify(self, masked_text: str, allowed_intents: Sequence[str]) -> Optional[str]:
        """Return one of ``allowed_intents`` (or "unclear") or None if the model fails or answers off-list."""
        # "unclear" is always offered so the model can abstain instead of being forced to guess for gibberish.
        allowed_intents = tuple(allowed_intents) + ((UNCLEAR,) if UNCLEAR not in allowed_intents else ())
        body = json.dumps({
            "model": self._model,
            "temperature": 0,    # same message, same label: deterministic behaviour is easier to test and to explain
            "max_tokens": 12,    # a label is only a few tokens; a short cap also bounds how long a reply can take
            "messages": [
                {"role": "system", "content": build_system_prompt(allowed_intents)},
                {"role": "user", "content": masked_text},
            ],
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:   # only hosted services need a key; a local Ollama model works without one
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            raw = self._transport(self._url, headers, body, self._timeout)
            content = json.loads(raw)["choices"][0]["message"]["content"]
        # Every realistic failure (server down, timeout, bad JSON, unexpected shape) is logged by type only and becomes None,
        # so the caller can ask the user to rephrase. The log never contains the message text or the model's reply.
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            _log.warning("llm fallback failed", extra={"source": "llm", "detail": type(exc).__name__})
            return None
        label = re.sub(r"[^a-z_]", "", str(content).lower())   # tolerate quotes, a full stop or a newline around the label
        if label not in allowed_intents:   # anything outside the allowlist is discarded, whatever the model says
            _log.warning("llm fallback returned an unknown label", extra={"source": "llm", "detail": "off_list"})
            return None
        return label
