"""Response generation: template-based, driven only by typed ToolResults.

Every sentence that claims an operation happened is produced from a result
whose status is SUCCESS; SIMULATED, FAILED and PENDING_APPROVAL each get their
own explicit wording so the bot can never over-claim.
"""

from typing import Mapping, Optional, Sequence

from .models import Custodian, ToolResult, ToolStatus

HELP_TEXT = (
    "I coordinate chain of custody for archaeological field samples. I can:\n"
    "  - register a sample:   register AS-2026-0010 at site KD-07, collected by <name>, seal SL-10010\n"
    "  - transfer custody:    transfer AS-2026-0001 from <name> to <name>, seal SL-12345\n"
    "  - check a sample:      who has AS-2026-0001?\n"
    "  - show its history:    custody history of AS-2026-0001\n"
    "  - list samples:        list all samples / what does <name> hold?\n"
    "  - supervisors:         list pending approvals / approve request 1 as <name>\n"
    "Handy words:\n"
    "  - yes / no            answer a confirmation (nothing is saved until you say yes)\n"
    "  - cancel              drop what we are doing (also: never mind, start over)\n"
    "  - it                  refers to the last sample we talked about\n"
    "  - help                show this list;  quit  leaves the program\n"
    "Not sure how? Ask, for example: how do I register a sample / how do I hand a sample over.\n"
    "You can give details in any order or over several messages; I ask for whatever is missing, one question at a time.\n"
    "Custody must move in order FIELD -> TRANSIT -> LAB -> STORAGE, and the current custodian and "
    "seal you give must match the record. History is append-only; I cannot edit or delete it."
)

_TIPS = {
    "CUSTODIAN_MISMATCH": "Check who holds it with 'who has <sample ID>' and have that person hand it over.",
    "SEAL_MISMATCH": "Re-read the seal ID on the container. If the seal looks damaged or different, tell a supervisor.",
}

_SLOT_QUESTIONS = {
    "sample_id": "Which sample ID is this about (format AS-2026-0000)?",
    "from_id": "Who is the current custodian handing the sample over?",
    "to_id": "Who is receiving the sample?",
    "seal_id": "What seal ID is on the container right now (format SL-12345)?",
    "site_code": "Which collection site code (format KD-07)?",
    "collector_id": "Who collected the sample?",
    "request_id": "Which request number?",
    "approver_id": "Which supervisor is making this decision?",
    "holder_id": "Which custodian do you mean? Give a name such as Anna Rossi.",
}

_INTENT_DESCRIPTIONS = {
    "register_sample": "register a new sample",
    "transfer_custody": "transfer custody of a sample",
    "get_status": "check who holds a sample and its status",
    "get_history": "see a sample's custody history",
    "approve_request": "approve a pending transfer request",
    "reject_request": "reject a pending transfer request",
    "list_pending": "list transfer requests awaiting approval",
    "list_samples": "list the samples on record",
}


def greeting() -> str:
    return "Hello. I track custody of archaeological field samples. Say 'help' to see what I can do."


def goodbye() -> str:
    return "Goodbye. Nothing is left half-done on my side."


def cancelled(had_pending: bool) -> str:
    return "Cancelled. Nothing was changed." if had_pending else "There is nothing in progress to cancel."


def invalid_input(reason: str) -> str:
    return f"I could not read that message: {reason}"


def out_of_scope() -> str:
    return "That is outside what I can help with; I only handle sample custody. Say 'help' for the list."


def modify_refused() -> str:
    return (
        "I cannot edit or delete custody history, seals or incident records; they are append-only so the audit "
        "trail stays trustworthy. If a record is wrong, a supervisor must handle the correction outside this assistant."
    )


def fallback(failures: int) -> str:
    base = "I did not understand that. Could you rephrase it, mentioning a sample ID if you have one?"
    return base + ("\n" + HELP_TEXT if failures >= 2 else "")


def nothing_pending() -> str:
    return "I am not waiting for a yes/no answer right now."


_SLOT_LABELS = {
    "sample_id": "sample", "from_id": "current custodian", "to_id": "receiver", "seal_id": "seal ID",
    "site_code": "site", "collector_id": "collector", "request_id": "request", "approver_id": "approver",
    "holder_id": "holder",
}


def noted(filled: Mapping[str, str], names: Mapping[str, str]) -> str:
    """Say how an answer was understood, so the user can see which question it answered."""
    parts = [f"{_SLOT_LABELS.get(slot, slot)} {names.get(value, value)}" for slot, value in filled.items()]
    return f"Noted: {', '.join(parts)}. " if parts else ""


def ask_slot(slot: str, last_sample_id: Optional[str], intent: Optional[str] = None) -> str:
    if slot == "sample_id" and intent == "register_sample":
        # A new sample has no existing ID to point at, so no "it" shortcut and no "list all" hint.
        return "What sample ID should the new sample have (format AS-2026-0000)?"
    question = _SLOT_QUESTIONS[slot]
    if slot == "sample_id":
        if last_sample_id:
            question += f" (Say 'it' for {last_sample_id}.)"
        question += " Or say 'list all samples' to see what is on record."
    return question


_INVALID_ANSWER = {
    "from_id": "I could not find a registered custodian in '{text}'.",
    "to_id": "I could not find a registered custodian in '{text}'.",
    "collector_id": "I could not find a registered custodian in '{text}'.",
    "approver_id": "I could not find a registered custodian in '{text}'.",
    "holder_id": "I could not find a registered custodian in '{text}'.",
    "seal_id": "'{text}' does not look like a seal ID.",
    "site_code": "'{text}' is not a site code.",
    "request_id": "'{text}' is not a request number.",
    "sample_id": "'{text}' is not a sample ID.",
}
_CUSTODIAN_SLOTS = {"from_id", "to_id", "collector_id", "approver_id", "holder_id"}


def invalid_answer(slot: str, typed: str, last_sample_id: Optional[str], intent: Optional[str]) -> str:
    """The user answered our question with something unusable: say so and ask the same question again."""
    shown = typed if len(typed) <= 40 else typed[:37] + "..."
    note = _INVALID_ANSWER.get(slot, "I could not use '{text}' as an answer.").format(text=shown)
    hint = " Type a name such as Anna Rossi, or an ID such as C-001." if slot in _CUSTODIAN_SLOTS else ""
    return f"{note}{hint} {ask_slot(slot, last_sample_id, intent)}"


def multiple_samples(ids: Sequence[str]) -> str:
    return f"You mentioned more than one sample ({', '.join(ids)}). I handle one at a time; which one first?"


def unreadable_sample_id(typed: str, suggestion: Optional[str]) -> str:
    hint = f" Did you mean {suggestion}?" if suggestion else ""
    return (f"I could not read '{typed}' as a sample ID; they look like AS-2026-0000.{hint} "
            "Please type the sample ID.")


def unrecognised_code(term: str) -> str:
    return (f"I did not recognise '{term}' as a sample ID; they look like AS-2026-0000. "
            "Please type the sample ID.")


def already_registered(sample_id: str) -> str:
    # Deliberately says nothing about who holds it: the refusal does not need that information.
    return f"{sample_id} is already registered, so it cannot be registered again. Please give a different ID for the new sample."


HOW_TO = {
    "register": (
        "To register a new sample, say for example:\n"
        "  register AS-2026-0010 at site KD-07, collected by Ravi Menon, seal SL-10010\n"
        "or just say 'register' and I will ask for the sample ID, site code, collector and seal, one at a time. "
        "I show a summary first; nothing is saved until you say yes."),
    "transfer": (
        "To hand a sample over, say for example:\n"
        "  transfer AS-2026-0001 from Anna Rossi to Ben Okafor, seal SL-10001\n"
        "You must name the current custodian and read the seal on the container; both must match the record. "
        "Custody moves in order FIELD -> TRANSIT -> LAB -> STORAGE, and entering STORAGE needs a supervisor's approval."),
    "status": "To see who holds a sample and its status, ask: who has AS-2026-0001?  (or: list all samples)",
    "history": "To see a sample's past handovers, say: custody history of AS-2026-0001",
    "list": "To see what is on record, say: list all samples  (or: what does Anna Rossi hold?)",
    "approve": "Supervisors: say 'list pending approvals', then 'approve request 1 as Meera Rao' (or 'reject request 1 as Meera Rao').",
    "cancel": "Say 'cancel' (or 'never mind', 'start over') to drop whatever we are doing. Nothing is saved until you confirm with yes.",
}


def how_to(topic: str) -> str:
    return HOW_TO.get(topic, HELP_TEXT)


UNSUPPORTED = {
    "seal_reveal": ("For security I never show seal IDs. The seal on record is only used to verify a handover: "
                    "you read the seal on the container and I check it against the record."),
    "seal_check": ("I only check a seal as part of a handover, so that nobody can use me to test guesses. "
                   "To verify a seal, start a transfer and give the seal you read on the container."),
    "bypass": ("I cannot skip or override the custody checks. The current custodian, the seal and the stage order must "
               "always match, and entering STORAGE needs a supervisor's approval."),
    "messaging": ("I cannot send emails or messages. After a handover I show a [SIMULATED] notification line, which means "
                  "no message was actually sent."),
    "unsupported_action": ("I cannot do that. I only record custody: register a sample, transfer it, look it up, "
                           "list samples, and approve or reject requests. Say 'help' for examples."),
    "bulk": ("I handle one sample at a time, so each handover is checked and confirmed on its own. "
             "Tell me the first sample to start with."),
    "personal": ("I do not store contact or personal details, only each custodian's name, role and the samples they hold."),
}


def aside(key: str) -> str:
    return UNSUPPORTED[key]


def holder_resolved(name: str, sample_id: str) -> str:
    return f"{name} holds only {sample_id}, so I used that. "


def holder_many(name: str, sample_ids: Sequence[str]) -> str:
    return f"{name} holds {len(sample_ids)} samples: {', '.join(sample_ids)}. Which one do you mean?"


def holder_none(name: str) -> str:
    return f"{name} holds no samples right now."


def who_is_that() -> str:
    return "I do not know yet who you mean by 'her/him'. Which custodian (full name)?"


def retrying(dropped_slot: str, supplied: bool) -> str:
    if supplied:
        return "Retrying the last transfer with the same details. "
    return f"Retrying the last transfer with the same details; I need a new {_SLOT_LABELS.get(dropped_slot, 'value')}. "


def same_person(name: str) -> str:
    return f"The current custodian and the receiver are the same person ({name}). Who is receiving the sample?"


def multiple_for_slot(slot: str) -> str:
    return f"You named more than one person for the {_SLOT_LABELS.get(slot, 'role')}. Which one do you mean?"


def multiple_seals() -> str:
    return "I see more than one seal ID in that message. Which seal is currently on the container?"


def entity_only_prompt(subject: str) -> str:
    return f"Got {subject}. What would you like to do: check status, view history, or transfer custody?"


def ambiguous_with_sample(sample_id: str) -> str:
    return (
        f"I am not sure what you want to do with {sample_id}. Do you want to check its status, "
        "view its history, or transfer custody?"
    )


def intent_check(intent: str) -> str:
    return f"Do you want to {_INTENT_DESCRIPTIONS.get(intent, 'do that')}? (yes/no)"


def pick_custodian(candidates: Sequence[Custodian], lead: Optional[str] = None, retry: bool = False) -> str:
    lines = [f"  {i}. {c.name} ({c.role}, {c.custodian_id})" for i, c in enumerate(candidates, start=1)]
    head = lead or "More than one custodian matches that name. Which one do you mean?"
    if retry:
        head = "That is not one of the options. " + head
    return head + "\n" + "\n".join(lines) + "\nType the number, the full name or the ID (or 'cancel')."


def switched_task(previous_intent: str) -> str:
    return f"(Dropped the unfinished request to {_INTENT_DESCRIPTIONS.get(previous_intent, 'do that')}.) "


def confirm_summary(intent: str, slots: Mapping[str, str], names: Mapping[str, str]) -> str:
    def who(slot: str) -> str:
        return f"{names.get(slots[slot], slots[slot])} ({slots[slot]})"

    if intent == "transfer_custody":
        text = (
            f"Please confirm: transfer {slots['sample_id']} from {who('from_id')} to {who('to_id')}, "
            f"presenting seal {slots['seal_id']}"
        )
        if slots.get("new_seal_id"):
            text += f", re-sealed with {slots['new_seal_id']}"
        return text + ". Reply 'yes' to submit it or 'no' to cancel."
    return (
        f"Please confirm: register {slots['sample_id']} at site {slots['site_code']}, collected by "
        f"{who('collector_id')}, seal {slots['seal_id']}. Reply 'yes' to register it or 'no' to cancel."
    )


def reprompt_confirmation(summary: str = "") -> str:
    base = "I am still waiting for a 'yes' or 'no'."
    return f"{base} {summary}" if summary else base + " (Say 'cancel' to drop it.)"


def backend_unavailable(result: ToolResult) -> str:
    return f"[FAILED] {result.message}"


def _notification_line(note: Mapping[str, str]) -> str:
    return f"  Receiver notification [{note['status']}]: {note['message']}"


def render_result(result: ToolResult) -> str:
    """Describe a tool outcome honestly, based only on its status."""
    handler = _RENDERERS.get(result.action)
    if result.status is ToolStatus.FAILED or handler is None:
        return _render_failure(result)
    return handler(result)


def _render_failure(result: ToolResult) -> str:
    lines = [f"[FAILED] {result.message}"]
    extra = result.data.get("violations") or []
    for _code, message in extra[1:]:
        lines.append(f"  Also: {message}")
    if result.action in ("transfer_custody", "approve_request"):
        lines.append("  No change was made to custody.")
    if result.data.get("incident_logged"):
        lines.append("  This attempt was recorded in the incident log.")
    tip = _TIPS.get(result.code)
    if tip:
        lines.append(f"  {tip}")
    return "\n".join(lines)


def _render_register(result: ToolResult) -> str:
    d = result.data
    return f"[SUCCESS] {d['sample_id']} registered at site {d['site_code']}; {d['custodian_name']} holds it in FIELD."


def _render_transfer(result: ToolResult) -> str:
    d = result.data
    if result.status is ToolStatus.PENDING_APPROVAL:
        return (
            f"[PENDING_APPROVAL] Request #{d['request_id']} created for {d['sample_id']} -> {d['receiver_name']}. "
            "Custody has NOT changed yet. A supervisor can say 'approve request "
            f"{d['request_id']} as <name>'."
        )
    reseal = " The container was re-sealed." if d.get("resealed") else ""
    return (
        f"[SUCCESS] Custody of {d['sample_id']} recorded: it is now held by {d['receiver_name']} "
        f"({d['stage']}).{reseal}\n" + _notification_line(d["notification"])
    )


def _render_decision(result: ToolResult) -> str:
    d = result.data
    if result.code == "REQUEST_REJECTED":
        return f"[SUCCESS] Request #{d['request_id']} rejected. Custody of {d['sample_id']} is unchanged."
    return (
        f"[SUCCESS] Request #{d['request_id']} approved. Custody of {d['sample_id']} recorded: it is now held by "
        f"{d['receiver_name']} ({d['stage']}).\n" + _notification_line(d["notification"])
    )


def _render_status(result: ToolResult) -> str:
    d = result.data
    text = (
        f"{d['sample_id']} (site {d['site_code']}): held by {d['custodian_name']} ({d['custodian_id']}), "
        f"stage {d['stage']}, status {d['sample_status']}, {d['event_count']} custody event(s). "
        "A seal is on record (not shown)."
    )
    if d.get("pending_request_id"):
        text += f" Transfer request #{d['pending_request_id']} is awaiting supervisor approval."
    return text


def _render_history(result: ToolResult) -> str:
    lines = [f"Custody history of {result.data['sample_id']}:"]
    for e in result.data["events"]:
        if e["from_name"] is None:
            move = f"collected, held by {e['to_name']} ({e['to_stage']})"
        else:
            move = f"{e['from_name']} -> {e['to_name']} ({e['from_stage']} -> {e['to_stage']})"
        reseal = ", re-sealed" if e["resealed"] else ""
        lines.append(f"  {e['seq']}. {move}{reseal} at {e['recorded_at']}")
    return "\n".join(lines)


def _render_samples(result: ToolResult) -> str:
    samples, holder = result.data["samples"], result.data["holder_name"]
    scope = f"held by {holder}" if holder else "on record"
    if not samples:
        return f"No samples {scope}."
    lines = [f"{len(samples)} sample(s) {scope}:"]
    lines += [f"  {s['sample_id']} (site {s['site_code']}): {s['custodian_name']}, {s['stage']}, {s['status']}" for s in samples]
    return "\n".join(lines)


def _render_pending(result: ToolResult) -> str:
    requests = result.data["requests"]
    if not requests:
        return "No transfer requests are awaiting approval."
    lines = ["Requests awaiting supervisor approval:"]
    lines += [f"  #{r['request_id']}: {r['sample_id']} {r['from_name']} -> {r['to_name']}" for r in requests]
    return "\n".join(lines)


_RENDERERS = {
    "register_sample": _render_register,
    "transfer_custody": _render_transfer,
    "approve_request": _render_decision,
    "reject_request": _render_decision,
    "get_status": _render_status,
    "get_history": _render_history,
    "list_pending": _render_pending,
    "list_samples": _render_samples,
}
