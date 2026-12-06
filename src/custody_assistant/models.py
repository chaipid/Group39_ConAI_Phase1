"""Domain types shared by the tool layer, dialogue manager and response generator."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# Plain data types only: no behaviour lives here, so every other module can import these without creating import cycles.
class ToolStatus(str, Enum):
    """Outcome classes every backend action must report (assignment D4).

    The chatbot may only say an operation happened when the status says so.
    """

    SUCCESS = "SUCCESS"                    # the action really executed and was persisted
    SIMULATED = "SIMULATED"                # no real side effect; explicitly a simulation
    FAILED = "FAILED"                      # rejected by a rule, invalid input, or backend error
    PENDING_APPROVAL = "PENDING_APPROVAL"  # recorded as a request; nothing changed yet


# Ordered custody stages. A transfer must move exactly one step forward.
STAGES = ("FIELD", "TRANSIT", "LAB", "STORAGE")

# Which stage a custodian role is allowed to hold a sample in.
ROLE_STAGE = {
    "COLLECTOR": "FIELD",
    "COURIER": "TRANSIT",
    "LAB_TECH": "LAB",
    "ARCHIVIST": "STORAGE",
}

# SUPERVISOR never holds samples; the role exists to approve restricted transfers.
SUPERVISOR_ROLE = "SUPERVISOR"
ROLES = tuple(ROLE_STAGE) + (SUPERVISOR_ROLE,)

# Entering these stages needs a supervisor decision before custody changes.
APPROVAL_REQUIRED_STAGES = frozenset({"STORAGE"})

# Intents that start a custody task (as opposed to chit-chat, help, refusals or cancel).
TASK_INTENTS = frozenset({
    "register_sample", "transfer_custody", "get_status", "get_history",
    "approve_request", "reject_request", "list_pending", "list_samples",
})

# A COMPROMISED sample is locked: the rules refuse to move it until a person reviews it.
SAMPLE_STATUS_ACTIVE = "ACTIVE"
SAMPLE_STATUS_COMPROMISED = "COMPROMISED"


@dataclass(frozen=True)
class ToolResult:
    """Typed result of a backend action.

    ``code`` is a stable machine-readable reason (e.g. ``SEAL_MISMATCH``) so
    responses and tests do not depend on message wording.
    """

    status: ToolStatus
    action: str
    code: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status is ToolStatus.SUCCESS


# The dataclasses below are frozen (immutable) so a value read from the database cannot be changed by accident later.
@dataclass(frozen=True)
class Custodian:
    custodian_id: str
    name: str
    role: str
    active: bool = True


@dataclass(frozen=True)
class Sample:
    sample_id: str
    site_code: str
    seal_id: str
    current_custodian_id: str
    stage: str
    status: str


@dataclass(frozen=True)
class Violation:
    """A single reason a transfer is not allowed."""

    code: str
    message: str


@dataclass(frozen=True)
class CustodianMention:
    """A custodian found in user text. ``custodian_id`` is None when ambiguous."""

    custodian_id: Optional[str]
    candidates: tuple[str, ...]
    cue: Optional[str]  # "from", "to", "actor" or None
    text: str
