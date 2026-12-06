"""Pure custody-transfer rules (no I/O), so they can be unit-tested exhaustively.

The messages deliberately never include the seal ID on record: revealing it
would let anyone pass the seal check by echoing it back.
"""

from typing import Optional

from .models import (
    APPROVAL_REQUIRED_STAGES, ROLE_STAGE, SAMPLE_STATUS_ACTIVE, STAGES,
    Custodian, Sample, Violation,
)


def check_transfer(
    sample: Sample,
    claimed_from_id: str,
    presented_seal_id: str,
    receiver: Optional[Custodian],
) -> list[Violation]:
    """Return every rule the proposed transfer breaks (empty list means allowed)."""
    # All rules are collected, not just the first failure: the user sees every reason at once, and the incident log records
    # the full picture of a suspicious attempt (for example a wrong seal and a wrong stage together).
    violations: list[Violation] = []

    if sample.status != SAMPLE_STATUS_ACTIVE:
        violations.append(Violation(
            "SAMPLE_LOCKED",
            f"{sample.sample_id} is flagged {sample.status} and cannot be transferred until reviewed.",
        ))

    # The giver must be who the record says holds the sample: this is the "named custodian does not match" requirement.
    if claimed_from_id != sample.current_custodian_id:
        violations.append(Violation(
            "CUSTODIAN_MISMATCH",
            f"The named custodian does not match the current custodian on record for {sample.sample_id}.",
        ))

    # The seal read off the container must equal the recorded one. The message never repeats the recorded seal.
    if presented_seal_id != sample.seal_id:
        violations.append(Violation(
            "SEAL_MISMATCH",
            f"The seal ID presented does not match the seal on record for {sample.sample_id}.",
        ))

    if receiver is None or not receiver.active:
        violations.append(Violation("RECEIVER_UNKNOWN", "The receiving custodian is not an active registered custodian."))
        return violations   # the remaining checks need a real receiver, so stop here

    if receiver.custodian_id == sample.current_custodian_id:
        violations.append(Violation("SAME_CUSTODIAN", "The receiver already holds this sample."))

    # A role maps to the one stage it may hold (a supervisor maps to none: it approves but never holds samples).
    target_stage = ROLE_STAGE.get(receiver.role)
    if target_stage is None:
        violations.append(Violation(
            "RECEIVER_ROLE", f"{receiver.name} ({receiver.role}) cannot hold custody of samples."))
    else:
        violations.extend(_stage_order_violations(sample, target_stage))
    return violations


def _stage_order_violations(sample: Sample, target_stage: str) -> list[Violation]:
    """Custody must advance exactly one stage (FIELD -> TRANSIT -> LAB -> STORAGE); skipping or going back is refused."""
    current = STAGES.index(sample.stage)
    if current == len(STAGES) - 1:
        return [Violation("FINAL_STAGE", f"{sample.sample_id} is already in {sample.stage}; there is no further custody stage.")]
    expected = STAGES[current + 1]
    if target_stage != expected:
        return [Violation(
            "STAGE_ORDER",
            f"Custody must move in order: {sample.sample_id} is in {sample.stage}, so the next holder must be a "
            f"{expected} custodian, not {target_stage}.",
        )]
    return []


def requires_approval(target_stage: str) -> bool:
    """Entering a controlled stage (STORAGE) waits for a supervisor instead of changing custody at once."""
    return target_stage in APPROVAL_REQUIRED_STAGES
