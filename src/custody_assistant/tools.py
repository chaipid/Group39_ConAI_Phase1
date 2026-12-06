"""Backend tool layer: every state change and lookup the chatbot can perform.

Each public method returns a ToolResult whose status is the *only* source of
truth the response generator may use to claim an operation happened.
Inputs are re-validated here (system boundary) and SQL is always parameterised.
"""

import functools
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Callable, Iterator, Optional, Protocol

from . import rules
from .identifiers import is_custodian_id, is_sample_id, is_seal_id, is_site_code
from .logging_setup import get_logger
from .models import (
    ROLE_STAGE, SAMPLE_STATUS_ACTIVE, SUPERVISOR_ROLE,
    Custodian, Sample, ToolResult, ToolStatus,
)

MAX_LIST_LIMIT = 100   # an upper bound so one request cannot ask for an unbounded slice of the table
_log = get_logger()

DB_ERROR_MESSAGE = "The custody database is unavailable or returned an error. Nothing was changed."


# A Protocol (a shape, not a base class) so the simulated, failing and any future real notifier are interchangeable.
class Notifier(Protocol):
    def send(self, receiver: Custodian, text: str) -> ToolResult: ...


class SimulatedNotifier:
    """Stands in for an email/SMS gateway. Nothing is sent, and it says so."""

    def send(self, receiver: Custodian, text: str) -> ToolResult:
        return ToolResult(
            ToolStatus.SIMULATED, "notify_receiver", "NOTIFY_SIMULATED",
            f"Notification to {receiver.name} was simulated; no message was actually sent.",
        )


class UnavailableNotifier:
    """Models an unreachable notification service so failure handling can be tested."""

    def send(self, receiver: Custodian, text: str) -> ToolResult:
        return ToolResult(
            ToolStatus.FAILED, "notify_receiver", "NOTIFY_UNAVAILABLE",
            f"The notification service is unavailable; {receiver.name} was not notified.",
        )


def make_notifier(mode: str) -> Notifier:
    """Choose the notifier from the settings; anything but "unavailable" is the safe simulated one."""
    if mode == "unavailable":
        return UnavailableNotifier()
    return SimulatedNotifier()


def _now() -> str:
    # UTC with an explicit offset, so timestamps in the chain of custody are unambiguous wherever the program runs.
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fail(action: str, code: str, message: str, **data) -> ToolResult:
    """Build a FAILED result; ``code`` is the stable reason that tests and the dialogue rely on, not the wording."""
    return ToolResult(ToolStatus.FAILED, action, code, message, dict(data))


def _guarded(method: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
    """Convert database errors into a FAILED result and log every outcome.

    A database problem becomes an ordinary FAILED result with "Nothing was changed", so the chatbot can report it
    truthfully instead of crashing or implying success.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs) -> ToolResult:
        try:
            result = method(self, *args, **kwargs)
        except sqlite3.Error:
            _log.exception("tool database error", extra={"action": method.__name__, "status": "FAILED", "code": "DB_ERROR"})
            return _fail(method.__name__, "DB_ERROR", DB_ERROR_MESSAGE)
        _log.info(
            "tool call", extra={
                "action": result.action, "status": result.status.value, "code": result.code,
                "sample_id": result.data.get("sample_id"), "request_id": result.data.get("request_id"),
            },
        )
        return result

    return wrapper


class CustodyTools:
    """Everything the assistant can do to the data. The dialogue layer calls these and never touches SQL itself."""

    def __init__(self, conn: sqlite3.Connection, notifier: Notifier):
        self._conn = conn
        self._notifier = notifier

    # ---- internal helpers -------------------------------------------------

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        # BEGIN IMMEDIATE takes the write lock up front: the checks and the writes of one action happen as a single step,
        # so two people cannot pass the same check and then both move the same sample.
        # A "return _fail(...)" inside the with-block ends normally, which commits what was written so far: that is how a
        # rejected attempt keeps its incident row while changing no custody data.
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:   # any error (even Ctrl-C) undoes the partial work
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    def _load_custodian(self, custodian_id: str) -> Optional[Custodian]:
        row = self._conn.execute(
            "SELECT custodian_id, name, role, active FROM custodians WHERE custodian_id = ?", (custodian_id,)
        ).fetchone()
        return Custodian(row["custodian_id"], row["name"], row["role"], bool(row["active"])) if row else None

    def _load_sample(self, sample_id: str) -> Optional[Sample]:
        row = self._conn.execute(
            "SELECT sample_id, site_code, seal_id, current_custodian_id, stage, status FROM samples WHERE sample_id = ?",
            (sample_id,),
        ).fetchone()
        return Sample(**dict(row)) if row else None

    def _seal_in_use(self, seal_id: str) -> bool:
        return self._conn.execute("SELECT 1 FROM samples WHERE seal_id = ?", (seal_id,)).fetchone() is not None

    def _record_incident(self, sample_id: Optional[str], kind: str, detail: str) -> None:
        # Rows are only ever added: the application has no code path that edits or deletes an incident.
        self._conn.execute(
            "INSERT INTO incidents (sample_id, kind, detail, recorded_at) VALUES (?, ?, ?, ?)",
            (sample_id, kind, detail, _now()),
        )

    def _apply_transfer(self, sample: Sample, receiver: Custodian, new_seal_id: Optional[str]) -> None:
        """Append the custody event and move the sample. Must run inside a transaction."""
        target_stage = ROLE_STAGE[receiver.role]
        # The next position in this sample's chain; UNIQUE (sample_id, seq) in the schema backs this up if two writers raced.
        seq = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM custody_events WHERE sample_id = ?", (sample.sample_id,)
        ).fetchone()[0]
        self._conn.execute(
            "INSERT INTO custody_events (sample_id, seq, from_custodian_id, to_custodian_id, from_stage,"
            " to_stage, new_seal_id, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (sample.sample_id, seq, sample.current_custodian_id, receiver.custodian_id,
             sample.stage, target_stage, new_seal_id, _now()),
        )
        self._conn.execute(
            "UPDATE samples SET current_custodian_id = ?, stage = ?, seal_id = ? WHERE sample_id = ?",
            (receiver.custodian_id, target_stage, new_seal_id or sample.seal_id, sample.sample_id),
        )

    def _violations_for(self, sample: Sample, from_id: str, seal_id: str,
                        receiver: Optional[Custodian], new_seal_id: Optional[str]):
        """The pure rules plus the one rule that needs the database: a replacement seal must not already belong to a sample."""
        violations = rules.check_transfer(sample, from_id, seal_id, receiver)
        if new_seal_id and self._seal_in_use(new_seal_id):
            violations.append(rules.Violation("NEW_SEAL_IN_USE", "The replacement seal ID is already assigned to another sample."))
        return violations

    def _notify(self, receiver: Custodian, sample_id: str) -> dict:
        text = f"Custody of {sample_id} has been transferred to you."
        try:
            result = self._notifier.send(receiver, text)
        # The transfer is already committed at this point; a notification problem is reported next to it, never allowed to
        # undo it or to be hidden.
        except Exception:  # external service: any failure must degrade, not crash the transfer
            _log.exception("notifier raised", extra={"action": "notify_receiver", "status": "FAILED"})
            result = _fail("notify_receiver", "NOTIFY_ERROR", f"Notification to {receiver.name} failed unexpectedly.")
        return {"status": result.status.value, "code": result.code, "message": result.message}

    # ---- public tools -----------------------------------------------------

    @_guarded
    def custodian_directory(self) -> ToolResult:
        """Active custodians, loaded every turn so the name lookup always matches the table (no stale copy in memory)."""
        rows = self._conn.execute(
            "SELECT custodian_id, name, role, active FROM custodians WHERE active = 1 ORDER BY custodian_id"
        ).fetchall()
        custodians = [Custodian(r["custodian_id"], r["name"], r["role"], True) for r in rows]
        return ToolResult(ToolStatus.SUCCESS, "custodian_directory", "OK", "Custodians loaded.", {"custodians": custodians})

    @_guarded
    def register_sample(self, sample_id: str, site_code: str, collector_id: str, seal_id: str) -> ToolResult:
        """Add a new sample in FIELD with its seal and a first custody event. Refuses duplicates and non-collectors."""
        action = "register_sample"
        # Re-validate here even though the language layer already extracted these values: this is the system boundary.
        for ok, label in ((is_sample_id(sample_id), "sample ID"), (is_site_code(site_code), "site code"),
                          (is_custodian_id(collector_id), "collector ID"), (is_seal_id(seal_id), "seal ID")):
            if not ok:
                return _fail(action, "INVALID_INPUT", f"The {label} is not in a valid format.")
        with self._transaction():
            # Checks run inside the transaction so a duplicate cannot slip in between the check and the insert.
            collector = self._load_custodian(collector_id)
            if collector is None or not collector.active or collector.role != "COLLECTOR":
                return _fail(action, "INVALID_COLLECTOR", "Samples can only be registered to an active field collector.", sample_id=sample_id)
            if self._load_sample(sample_id) is not None:
                return _fail(action, "DUPLICATE_SAMPLE", f"{sample_id} is already registered.", sample_id=sample_id)
            if self._seal_in_use(seal_id):
                return _fail(action, "SEAL_IN_USE", "That seal ID is already assigned to another sample.", sample_id=sample_id)
            self._conn.execute(
                "INSERT INTO samples (sample_id, site_code, seal_id, current_custodian_id, stage, status, created_at)"
                " VALUES (?, ?, ?, ?, 'FIELD', ?, ?)",
                (sample_id, site_code, seal_id, collector_id, SAMPLE_STATUS_ACTIVE, _now()),
            )
            self._conn.execute(
                "INSERT INTO custody_events (sample_id, seq, from_custodian_id, to_custodian_id, from_stage,"
                " to_stage, recorded_at) VALUES (?, 1, NULL, ?, NULL, 'FIELD', ?)",
                (sample_id, collector_id, _now()),
            )
        return ToolResult(
            ToolStatus.SUCCESS, action, "REGISTERED", f"{sample_id} registered at site {site_code}.",
            {"sample_id": sample_id, "site_code": site_code, "custodian_name": collector.name},
        )

    @_guarded
    def transfer_custody(self, sample_id: str, from_id: str, to_id: str, presented_seal_id: str,
                         new_seal_id: Optional[str] = None) -> ToolResult:
        """Hand a sample to the next stage's custodian, after every rule passes. May instead create an approval request."""
        action = "transfer_custody"
        checks = ((is_sample_id(sample_id), "sample ID"), (is_custodian_id(from_id), "current-custodian ID"),
                  (is_custodian_id(to_id), "receiver ID"), (is_seal_id(presented_seal_id), "seal ID"),
                  (new_seal_id is None or is_seal_id(new_seal_id), "replacement seal ID"))
        for ok, label in checks:
            if not ok:
                return _fail(action, "INVALID_INPUT", f"The {label} is not in a valid format.")

        with self._transaction():
            sample = self._load_sample(sample_id)
            if sample is None:
                return _fail(action, "NOT_FOUND", f"No sample {sample_id} is registered.")
            receiver = self._load_custodian(to_id)
            violations = self._violations_for(sample, from_id, presented_seal_id, receiver, new_seal_id)
            if violations:
                # Each broken rule is logged as an incident (the audit trail of suspicious attempts) and nothing else changes.
                for v in violations:
                    self._record_incident(sample_id, v.code, f"Rejected transfer attempt: {v.code} (from={from_id}, to={to_id})")
                return _fail(action, violations[0].code, violations[0].message, sample_id=sample_id,
                             incident_logged=True, violations=[(v.code, v.message) for v in violations])

            if rules.requires_approval(ROLE_STAGE[receiver.role]):
                # Entering STORAGE: only one open request per sample, and custody stays where it is until a supervisor approves.
                pending = self._conn.execute(
                    "SELECT request_id FROM transfer_requests WHERE sample_id = ? AND status = 'PENDING'", (sample_id,)
                ).fetchone()
                if pending:
                    return _fail(action, "PENDING_EXISTS",
                                 f"Request {pending['request_id']} for {sample_id} is already awaiting approval.",
                                 sample_id=sample_id, request_id=pending["request_id"])
                cur = self._conn.execute(
                    "INSERT INTO transfer_requests (sample_id, from_custodian_id, to_custodian_id, presented_seal_id,"
                    " new_seal_id, requested_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (sample_id, from_id, to_id, presented_seal_id, new_seal_id, _now()),
                )
                return ToolResult(
                    ToolStatus.PENDING_APPROVAL, action, "APPROVAL_REQUIRED",
                    f"Transfer into {ROLE_STAGE[receiver.role]} needs supervisor approval. Custody has NOT changed yet.",
                    {"sample_id": sample_id, "request_id": cur.lastrowid, "receiver_name": receiver.name},
                )
            self._apply_transfer(sample, receiver, new_seal_id)

        return ToolResult(
            ToolStatus.SUCCESS, action, "TRANSFERRED", f"Custody of {sample_id} moved to {receiver.name}.",
            {"sample_id": sample_id, "receiver_name": receiver.name, "stage": ROLE_STAGE[receiver.role],
             "resealed": new_seal_id is not None, "notification": self._notify(receiver, sample_id)},
        )

    @_guarded
    def decide_request(self, request_id: int, approver_id: str, approve: bool) -> ToolResult:
        """A supervisor approves or rejects a pending request. Approval re-checks every rule at the moment of approving."""
        action = "approve_request" if approve else "reject_request"
        # bool is a subclass of int in Python, so True would otherwise pass as request number 1.
        if isinstance(request_id, bool) or not isinstance(request_id, int) or request_id < 1:
            return _fail(action, "INVALID_INPUT", "The request number is not valid.")
        if not is_custodian_id(approver_id):
            return _fail(action, "INVALID_INPUT", "The approver ID is not in a valid format.")

        with self._transaction():
            approver = self._load_custodian(approver_id)
            if approver is None or not approver.active or approver.role != SUPERVISOR_ROLE:
                # Anyone can type a name, so a non-supervisor attempt is refused and recorded.
                self._record_incident(None, "UNAUTHORIZED_DECISION", f"Decision on request {request_id} by non-supervisor {approver_id}")
                return _fail(action, "NOT_AUTHORIZED", "Only a registered supervisor can approve or reject transfer requests.", request_id=request_id)
            row = self._conn.execute("SELECT * FROM transfer_requests WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                return _fail(action, "NOT_FOUND", f"There is no transfer request {request_id}.", request_id=request_id)
            if row["status"] != "PENDING":
                return _fail(action, "ALREADY_DECIDED", f"Request {request_id} was already {row['status'].lower()}.", request_id=request_id)

            sample_id = row["sample_id"]
            if not approve:
                self._close_request(request_id, "REJECTED", approver_id, "Rejected by supervisor")
                return ToolResult(ToolStatus.SUCCESS, action, "REQUEST_REJECTED",
                                  f"Request {request_id} rejected. Custody of {sample_id} is unchanged.",
                                  {"sample_id": sample_id, "request_id": request_id})

            sample = self._load_sample(sample_id)
            receiver = self._load_custodian(row["to_custodian_id"])
            violations = self._violations_for(sample, row["from_custodian_id"], row["presented_seal_id"], receiver, row["new_seal_id"])
            # The request may be days old: custody, the seal or the receiver can have changed since, so the rules run again
            # here and an outdated request is closed instead of being applied blindly.
            if violations:  # the world changed since the request was made
                self._close_request(request_id, "REJECTED", approver_id, f"Invalid at approval: {violations[0].code}")
                for v in violations:
                    self._record_incident(sample_id, v.code, f"Approval of request {request_id} blocked: {v.code}")
                return _fail(action, violations[0].code,
                             f"Request {request_id} can no longer be approved and was closed: {violations[0].message}",
                             sample_id=sample_id, request_id=request_id, incident_logged=True)
            self._apply_transfer(sample, receiver, row["new_seal_id"])
            self._close_request(request_id, "APPROVED", approver_id, "Approved by supervisor")

        return ToolResult(
            ToolStatus.SUCCESS, action, "TRANSFERRED",
            f"Request {request_id} approved. Custody of {sample_id} moved to {receiver.name}.",
            {"sample_id": sample_id, "request_id": request_id, "receiver_name": receiver.name,
             "stage": ROLE_STAGE[receiver.role], "notification": self._notify(receiver, sample_id)},
        )

    def _close_request(self, request_id: int, status: str, approver_id: str, note: str) -> None:
        # Requests are closed (with who and when), never deleted, so the decision trail stays complete.
        self._conn.execute(
            "UPDATE transfer_requests SET status = ?, decided_by = ?, decided_at = ?, decision_note = ? WHERE request_id = ?",
            (status, approver_id, _now(), note, request_id),
        )

    @_guarded
    def check_seal_available(self, seal_id: str) -> ToolResult:
        """Is this seal ID free to assign? Lets the dialogue refuse a duplicate early; register_sample still enforces it."""
        action = "check_seal_available"
        if not is_seal_id(seal_id):
            return _fail(action, "INVALID_INPUT", "The seal ID is not in a valid format.")
        if self._seal_in_use(seal_id):
            return _fail(action, "SEAL_IN_USE", "That seal ID is already assigned to another sample.")
        return ToolResult(ToolStatus.SUCCESS, action, "OK", "The seal ID is free.")

    @_guarded
    def get_status(self, sample_id: str) -> ToolResult:
        """Where a sample is and who holds it. The seal is deliberately left out of the result."""
        action = "get_status"
        if not is_sample_id(sample_id):
            return _fail(action, "INVALID_INPUT", "The sample ID is not in a valid format.")
        row = self._conn.execute(
            "SELECT s.sample_id, s.site_code, s.stage, s.status, c.custodian_id, c.name AS custodian_name,"
            " (SELECT COUNT(*) FROM custody_events e WHERE e.sample_id = s.sample_id) AS events,"
            " (SELECT request_id FROM transfer_requests r WHERE r.sample_id = s.sample_id AND r.status = 'PENDING') AS pending"
            " FROM samples s JOIN custodians c ON c.custodian_id = s.current_custodian_id WHERE s.sample_id = ?",
            (sample_id,),
        ).fetchone()
        if row is None:
            return _fail(action, "NOT_FOUND", f"No sample {sample_id} is registered.")
        # The seal ID is deliberately not returned: it is the verification token for transfers.
        return ToolResult(ToolStatus.SUCCESS, action, "OK", "Status retrieved.", {
            "sample_id": row["sample_id"], "site_code": row["site_code"], "stage": row["stage"],
            "sample_status": row["status"], "custodian_id": row["custodian_id"],
            "custodian_name": row["custodian_name"], "event_count": row["events"],
            "pending_request_id": row["pending"],
        })

    @_guarded
    def get_history(self, sample_id: str) -> ToolResult:
        """The ordered chain of custody. It reports only that a re-seal happened, never the seal numbers."""
        action = "get_history"
        if not is_sample_id(sample_id):
            return _fail(action, "INVALID_INPUT", "The sample ID is not in a valid format.")
        if self._load_sample(sample_id) is None:
            return _fail(action, "NOT_FOUND", f"No sample {sample_id} is registered.")
        # LEFT JOIN for the giver: the first event (collection) has no previous holder.
        rows = self._conn.execute(
            "SELECT e.seq, f.name AS from_name, t.name AS to_name, e.from_stage, e.to_stage, e.new_seal_id, e.recorded_at"
            " FROM custody_events e LEFT JOIN custodians f ON f.custodian_id = e.from_custodian_id"
            " JOIN custodians t ON t.custodian_id = e.to_custodian_id WHERE e.sample_id = ? ORDER BY e.seq",
            (sample_id,),
        ).fetchall()
        events = [{"seq": r["seq"], "from_name": r["from_name"], "to_name": r["to_name"],
                   "from_stage": r["from_stage"], "to_stage": r["to_stage"],
                   "resealed": r["new_seal_id"] is not None, "recorded_at": r["recorded_at"]} for r in rows]
        return ToolResult(ToolStatus.SUCCESS, action, "OK", "History retrieved.", {"sample_id": sample_id, "events": events})

    @_guarded
    def list_samples(self, holder_id: Optional[str] = None, limit: Optional[int] = None, from_end: bool = False) -> ToolResult:
        """List every sample, or only those a given custodian holds. Seal IDs are never included.

        ``limit`` shows only the first N (or, with ``from_end``, the last N) by sample ID; the total is still reported.
        """
        action = "list_samples"
        if limit is not None and not (isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= MAX_LIST_LIMIT):
            return _fail(action, "INVALID_INPUT", f"The number of samples to list must be between 1 and {MAX_LIST_LIMIT}.")
        holder_name = None
        if holder_id is not None:
            if not is_custodian_id(holder_id):
                return _fail(action, "INVALID_INPUT", "The custodian ID is not in a valid format.")
            holder = self._load_custodian(holder_id)
            if holder is None:
                return _fail(action, "NOT_FOUND", f"No custodian {holder_id} is registered.")
            holder_name = holder.name
        sql = ("SELECT s.sample_id, s.site_code, s.stage, s.status, c.name AS custodian_name FROM samples s"
               " JOIN custodians c ON c.custodian_id = s.current_custodian_id")
        rows = self._conn.execute(sql + (" WHERE s.current_custodian_id = ?" if holder_id else "") + " ORDER BY s.sample_id",
                                  (holder_id,) if holder_id else ()).fetchall()
        total = len(rows)
        if limit is not None and limit < total:
            rows = rows[-limit:] if from_end else rows[:limit]
        return ToolResult(ToolStatus.SUCCESS, action, "OK", "Samples listed.",
                          {"samples": [dict(r) for r in rows], "holder_name": holder_name,
                           "total": total, "limit": limit, "from_end": from_end})

    @_guarded
    def list_pending(self) -> ToolResult:
        """Requests waiting for a supervisor, oldest first."""
        rows = self._conn.execute(
            "SELECT r.request_id, r.sample_id, f.name AS from_name, t.name AS to_name FROM transfer_requests r"
            " JOIN custodians f ON f.custodian_id = r.from_custodian_id JOIN custodians t ON t.custodian_id = r.to_custodian_id"
            " WHERE r.status = 'PENDING' ORDER BY r.request_id"
        ).fetchall()
        return ToolResult(ToolStatus.SUCCESS, "list_pending", "OK", "Pending requests retrieved.",
                          {"requests": [dict(r) for r in rows]})
