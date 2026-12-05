"""Dialogue manager: multi-turn state, slot filling, clarification, confirmation.

State kept per session:
  frame    - the task in progress and the slots collected so far (so the user is
             never asked again for something already supplied)
  pending  - a question the bot is waiting on: confirm an action, pick between
             ambiguous custodians, or confirm a low-confidence intent guess
  last_sample_id - lets "who has it?" resolve to the sample just discussed
"""

import dataclasses
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from . import nlg
from .logging_setup import get_logger
from .models import TASK_INTENTS, Custodian, CustodianMention, ToolResult, ToolStatus
from .nlu import NLU, InvalidInput, Parse
from .tools import CustodyTools

_log = get_logger()

ACCEPT_CONFIDENCE = 0.6
CLARIFY_MIN_CONFIDENCE = 0.35
MIN_COVERAGE_FOR_GUESS = 0.5
_REAL_WORD_RE = re.compile(r"[A-Za-z]{3,}")
MAX_ANSWER_WORDS = 3   # a reply this short to one of our questions is treated as an attempted answer

CONFIRMED_INTENTS = frozenset({"register_sample", "transfer_custody"})
HOLDER_LOOKUP_INTENTS = frozenset({"get_status", "get_history"})  # "status of the sample held by Anna"
_RETRY_RE = re.compile(r"\b(?:again|retry|re-?try|same\s+(?:details|transfer|one))\b", re.I)
# Slot that a failed transfer got wrong, i.e. what must be re-asked on a retry; every other detail is kept.
RETRY_DROPS = {"SEAL_MISMATCH": "seal_id", "CUSTODIAN_MISMATCH": "from_id", "RECEIVER_UNKNOWN": "to_id",
               "RECEIVER_ROLE": "to_id", "STAGE_ORDER": "to_id", "SAME_CUSTODIAN": "to_id"}
# When the user corrects a summary with a bare name ("make it Priya Shah"), this is the slot they most likely mean.
CORRECTION_SLOT = {"transfer_custody": "to_id", "register_sample": "collector_id"}

REQUIRED_SLOTS = {
    "transfer_custody": ("sample_id", "from_id", "to_id", "seal_id"),
    "register_sample": ("sample_id", "site_code", "collector_id", "seal_id"),
    "get_status": ("sample_id",),
    "get_history": ("sample_id",),
    "approve_request": ("request_id", "approver_id"),
    "reject_request": ("request_id", "approver_id"),
    "list_pending": (),
    "list_samples": (),
}
CUSTODIAN_SLOTS = {
    "transfer_custody": ("from_id", "to_id"),
    "register_sample": ("collector_id",),
    "approve_request": ("approver_id",),
    "reject_request": ("approver_id",),
    "list_samples": ("holder_id",),   # optional: "what does Anna Rossi hold?"
}
# (intent, cue found next to the name in the sentence) -> slot that name fills
CUE_SLOT = {
    ("transfer_custody", "from"): "from_id",
    ("transfer_custody", "to"): "to_id",
    ("transfer_custody", "actor"): "from_id",
    ("register_sample", "actor"): "collector_id",
    ("approve_request", "actor"): "approver_id",
    ("reject_request", "actor"): "approver_id",
}


class BackendUnavailable(Exception):
    def __init__(self, result: ToolResult):
        super().__init__(result.message)
        self.result = result


@dataclass(frozen=True)
class BotReply:
    text: str
    intent: str
    results: tuple[ToolResult, ...] = ()


@dataclass
class Frame:
    intent: str
    slots: dict[str, Any] = field(default_factory=dict)
    awaiting: Optional[str] = None
    checked_sample: Optional[str] = None
    note: str = ""  # how a detail was worked out for the user (e.g. via the holder), shown with the next reply


@dataclass
class Pending:
    kind: str  # "confirm", "pick_custodian" or "intent_check"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class DialogueState:
    frame: Optional[Frame] = None
    pending: Optional[Pending] = None
    last_sample_id: Optional[str] = None
    last_custodian_id: Optional[str] = None  # the person talked about last, so "held by her" has an antecedent
    last_failed: Optional[tuple[dict[str, Any], str]] = None  # (slots, rule code) of a refused transfer, for "try again"
    turn: int = 0
    failures: int = 0


class DialogueSession:
    def __init__(self, tools: CustodyTools, nlu: NLU, session_id: Optional[str] = None):
        self._tools = tools
        self._nlu = nlu
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.state = DialogueState()
        self._directory: dict[str, Custodian] = {}

    @property
    def intent_mode(self) -> str:
        """Effective intent mode ("builtin" whenever no model is configured)."""
        return self._nlu.mode

    # ---- entry point ------------------------------------------------------

    def handle(self, raw_text: str) -> BotReply:
        st = self.state
        st.turn += 1
        try:
            unavailable: Optional[BackendUnavailable] = None
            try:
                custodians = self._load_directory()
            except BackendUnavailable as exc:  # degrade: help, greetings and how-to need no database
                custodians, unavailable = [], exc
            parse = self._nlu.parse(raw_text, custodians)
            self._directory = {c.custodian_id: c for c in custodians}
            parse = self._with_person_reference(parse)
            if unavailable is not None and (parse.intent in TASK_INTENTS or st.frame or st.pending):
                return self._reply(nlg.backend_unavailable(unavailable.result), "backend_unavailable", (unavailable.result,))
            _log.info("nlu", extra={
                "session_id": self.session_id, "turn": st.turn, "intent": parse.intent,
                "confidence": round(parse.confidence, 3), "source": parse.source,
            })
            reply = self._aside(parse) if (parse.unsupported or parse.how_to) else self._route(parse)
        except InvalidInput as exc:
            return self._reply(nlg.invalid_input(str(exc)), "invalid_input")
        except BackendUnavailable as exc:
            return self._reply(nlg.backend_unavailable(exc.result), "backend_unavailable", (exc.result,))
        except Exception:  # last-resort guard: a bug must not kill the session or leave stale state
            _log.exception("unhandled error in dialogue", extra={"session_id": self.session_id, "turn": st.turn})
            st.frame, st.pending = None, None
            return self._reply("Something went wrong on my side and nothing was changed. Please try again.", "error")
        return reply

    def _with_person_reference(self, parse: Parse) -> Parse:
        """Remember who was named, and let "held by her" mean the person discussed last."""
        st, e = self.state, parse.entities
        if e.person_pronoun and not e.custodians and st.last_custodian_id in self._directory:
            last = st.last_custodian_id
            e = dataclasses.replace(e, custodians=(CustodianMention(last, (last,), None, "her/him"),))
            parse = dataclasses.replace(parse, entities=e)
        named = [m.custodian_id for m in e.custodians if m.custodian_id]
        if named:
            st.last_custodian_id = named[-1]
        return parse

    def _aside(self, parse: Parse) -> BotReply:
        """Answer a how-to question or explain a request we cannot fulfil, without disturbing whatever is in progress."""
        st = self.state
        text = nlg.aside(parse.unsupported) if parse.unsupported else nlg.how_to(parse.how_to)
        if st.pending is not None:
            text += "\n(I am still waiting for your answer to my previous question.)"
        elif st.frame is not None and st.frame.awaiting:
            text += ("\n(We are still in the middle of a task. " + nlg.ask_slot(st.frame.awaiting, st.last_sample_id, st.frame.intent)
                     + " Or say 'cancel' to start over.)")
        return self._reply(text, "unsupported" if parse.unsupported else "how_to")

    # ---- routing ----------------------------------------------------------

    def _route(self, parse: Parse) -> BotReply:
        st = self.state
        if st.pending is not None:
            handled = self._handle_pending(parse)
            if handled is not None:
                return handled

        frame = st.frame
        if frame is None and st.last_failed and self._is_retry(parse):
            return self._retry_failed(parse)
        if frame is not None and frame.awaiting and self._is_slot_reply(parse, frame):
            return self._continue_frame(frame, parse)
        if frame is not None and frame.awaiting and self._is_failed_answer(parse):
            return self._reply(nlg.invalid_answer(frame.awaiting, parse.text, st.last_sample_id, frame.intent), frame.intent)
        if parse.entity_only and not (frame and frame.awaiting):
            return self._entity_only(parse)
        if parse.confidence < ACCEPT_CONFIDENCE:
            return self._low_confidence(parse)
        st.failures = 0
        return self._dispatch(parse, parse.intent)

    def _low_confidence(self, parse: Parse) -> BotReply:
        st = self.state
        if parse.polarity and not (st.frame and st.frame.awaiting):
            return self._reply(nlg.nothing_pending(), "nothing_pending")
        guess_ok = (
            parse.intent in TASK_INTENTS
            and parse.confidence >= CLARIFY_MIN_CONFIDENCE
            and parse.coverage >= MIN_COVERAGE_FOR_GUESS
            and _REAL_WORD_RE.search(parse.masked) is not None  # fragments like "A S" give nothing to guess from
        )
        if guess_ok:
            st.pending = Pending("intent_check", {"parse": parse, "intent": parse.intent})
            return self._reply(nlg.intent_check(parse.intent), "intent_check")
        if parse.entities.sample_ids:
            st.last_sample_id = parse.entities.sample_ids[0]
            return self._reply(nlg.ambiguous_with_sample(st.last_sample_id), "clarify_action")
        st.failures += 1
        text = nlg.fallback(st.failures)
        if st.frame and st.frame.awaiting:
            text += "\n" + nlg.ask_slot(st.frame.awaiting, st.last_sample_id, st.frame.intent)
        return self._reply(text, "fallback")

    def _dispatch(self, parse: Parse, intent: str) -> BotReply:
        st = self.state
        simple = {
            "greeting": nlg.greeting, "goodbye": nlg.goodbye, "help": lambda: nlg.HELP_TEXT,
            "out_of_scope": nlg.out_of_scope, "modify_history": nlg.modify_refused,
        }
        if intent in simple:
            return self._reply(simple[intent](), intent)
        if intent == "cancel":
            had_work = st.frame is not None or st.pending is not None
            st.frame, st.pending = None, None
            return self._reply(nlg.cancelled(had_work), intent)
        if intent not in TASK_INTENTS:
            return self._reply(nlg.fallback(st.failures), "fallback")

        prefix = ""
        if st.frame is not None and st.frame.intent == intent:
            frame = st.frame
        else:
            if st.frame is not None and st.frame.slots:
                prefix = nlg.switched_task(st.frame.intent)
            frame = Frame(intent)
            st.frame = frame
        return self._continue_frame(frame, parse, prefix)

    # ---- pending questions ------------------------------------------------

    def _handle_pending(self, parse: Parse) -> Optional[BotReply]:
        """Resolve the open question. Returns None when the user moved on to something else."""
        st = self.state
        pending = st.pending
        assert pending is not None
        moved_on = (
            parse.confidence >= ACCEPT_CONFIDENCE and not parse.entity_only
            and parse.polarity is None and parse.intent not in ("cancel", "out_of_scope")
        )

        if pending.kind == "pick_custodian":
            chosen = self._resolve_pick(parse, pending.payload["candidates"])
            if chosen is not None and st.frame is not None:
                st.pending = None
                st.frame.slots[pending.payload["slot"]] = chosen
                st.last_custodian_id = chosen
                names = {cid: c.name for cid, c in self._directory.items()}
                return self._advance(st.frame, nlg.noted({pending.payload["slot"]: chosen}, names))
            if parse.intent == "cancel" and parse.confidence >= ACCEPT_CONFIDENCE:  # the prompt offers 'cancel', so honour it
                st.pending, st.frame = None, None
                return self._reply(nlg.cancelled(True), "cancel")
            if moved_on:
                st.pending, st.frame = None, None
                return None
            return self._reply(nlg.pick_custodian(self._custodians(pending.payload["candidates"]), pending.payload.get("lead"), retry=True), "pick_custodian")

        if pending.kind == "intent_check":
            st.pending = None
            if parse.polarity == "yes":
                return self._dispatch(pending.payload["parse"], pending.payload["intent"])
            if parse.polarity == "no":
                return self._reply("Okay. Could you rephrase what you need?", "intent_check")
            return None

        polarity = parse.polarity or ("no" if parse.intent == "cancel" and parse.confidence >= ACCEPT_CONFIDENCE else None)
        if polarity == "yes" and st.frame is not None:
            st.pending = None
            return self._execute(st.frame)
        if polarity == "no" and st.frame is not None and self._is_correction(parse, st.frame):
            return self._correct_pending(st.frame, parse)  # "no, the receiver is Priya Nair" amends; a bare "no" cancels
        if polarity == "no":
            st.pending, st.frame = None, None
            return self._reply("Cancelled. Nothing was changed. Tell me the corrected details if you want to retry.", "cancel")
        if polarity is None and st.frame is not None and self._is_correction(parse, st.frame):
            return self._correct_pending(st.frame, parse)
        if moved_on:
            st.pending, st.frame = None, None
            return None
        return self._reply(nlg.reprompt_confirmation(pending.payload.get("summary", "")), "confirm")

    def _is_correction(self, parse: Parse, frame: Frame) -> bool:
        """At the confirm step, "no, the seal is SL-1" or "make it Priya Shah" amends the summary; it is not a new task."""
        e = parse.entities
        if not (e.custodians or e.seal_ids or e.new_seal_ids or e.site_codes or e.sample_ids):
            return False
        return parse.entity_only or parse.intent == frame.intent or parse.confidence < ACCEPT_CONFIDENCE

    def _correct_pending(self, frame: Frame, parse: Parse) -> BotReply:
        st = self.state
        st.pending = None
        before = dict(frame.slots)
        problem = self._fill_slots(frame, parse, correcting=True)
        if problem is not None:
            return problem
        changed = {k: v for k, v in frame.slots.items() if before.get(k) != v and k != "seal_id"}
        names = {cid: c.name for cid, c in self._directory.items()}
        note = "Updated. " if "seal_id" in frame.slots and before.get("seal_id") != frame.slots["seal_id"] and not changed else ""
        return self._advance(frame, note + nlg.noted(changed, names))

    def _resolve_pick(self, parse: Parse, candidates: list[str]) -> Optional[str]:
        ordinal = parse.entities.ordinal
        if ordinal is not None and -len(candidates) <= ordinal < len(candidates):
            return candidates[ordinal]
        for mention in parse.entities.custodians:
            if mention.custodian_id in candidates:
                return mention.custodian_id
        return None

    # ---- frames and slots -------------------------------------------------

    def _is_slot_reply(self, parse: Parse, frame: Frame) -> bool:
        """Is this message an answer to the question we just asked (rather than a new request)?"""
        e = parse.entities
        matching = {
            "sample_id": bool(e.sample_ids) or (e.pronoun_ref and self.state.last_sample_id is not None),
            "seal_id": bool(e.seal_ids or e.new_seal_ids),
            "site_code": bool(e.site_codes),
            "request_id": bool(e.request_ids),
        }.get(frame.awaiting, bool(e.custodians))
        required = REQUIRED_SLOTS[frame.intent]
        volunteered = (  # the user gave a different detail than the one asked for: keep it, then ask for what is still missing
            (frame.awaiting != "seal_id" and "seal_id" in required and bool(e.seal_ids or e.new_seal_ids))
            or (frame.awaiting != "site_code" and "site_code" in required and bool(e.site_codes))
            or any(CUE_SLOT.get((frame.intent, m.cue)) not in (None, frame.awaiting) for m in e.custodians)
        )
        if not (matching or volunteered):
            return False
        if parse.entity_only or parse.intent == frame.intent:
            return True
        return not (e.sample_ids and parse.confidence >= ACCEPT_CONFIDENCE)

    def _is_failed_answer(self, parse: Parse) -> bool:
        """A short reply to our own question that fits no slot and is not a command: it is a bad answer, not a new topic."""
        if len(parse.text.split()) > MAX_ANSWER_WORDS or parse.polarity:
            return False
        if parse.entity_only:  # just IDs/names/numbers that did not fit the question: never a new task by itself
            return True
        if parse.intent in ("cancel", "help", "greeting", "goodbye"):
            return False
        plausible_new_task = (parse.intent in TASK_INTENTS and parse.confidence >= CLARIFY_MIN_CONFIDENCE
                              and _REAL_WORD_RE.search(parse.masked) is not None)
        if plausible_new_task:  # "status of it" while asked for a seal is a topic change, not a failed answer
            return False
        return parse.intent == "out_of_scope" or parse.confidence < ACCEPT_CONFIDENCE

    def _continue_frame(self, frame: Frame, parse: Parse, prefix: str = "") -> BotReply:
        was_answering = frame.awaiting is not None
        before = dict(frame.slots)
        problem = self._fill_slots(frame, parse)
        if problem is not None:
            return problem
        prefix += frame.note
        frame.note = ""
        if was_answering:  # tell the user how the answer was understood, so the question it answered is visible
            filled = {k: v for k, v in frame.slots.items() if before.get(k) != v and k != "seal_id"}
            names = {cid: c.name for cid, c in self._directory.items()}
            prefix += nlg.noted(filled, names)
        if was_answering and "seal_id" in frame.slots and "seal_id" not in before:
            prefix += "Got the seal ID. "  # the seal is never echoed, but the user should know it was taken
        return self._advance(frame, prefix)

    def _fill_slots(self, frame: Frame, parse: Parse, correcting: bool = False) -> Optional[BotReply]:
        st, e, slots, intent = self.state, parse.entities, frame.slots, frame.intent

        if e.person_pronoun and not e.custodians and (intent == "list_samples" or intent in HOLDER_LOOKUP_INTENTS):
            frame.awaiting = "holder_id"  # nobody has been named yet, so "her" has no meaning
            return self._reply(nlg.who_is_that(), intent)

        sample_ids = list(dict.fromkeys(e.sample_ids))
        if len(sample_ids) > 1:
            if "sample_id" in REQUIRED_SLOTS[intent]:
                frame.awaiting = "sample_id"  # keep the task open so the user's answer continues it
            return self._reply(nlg.multiple_samples(sample_ids), intent)
        if sample_ids:
            if slots.get("sample_id") not in (None, sample_ids[0]):
                slots.clear()  # a different sample means a different case; do not mix details across samples
                frame.checked_sample = None
            slots["sample_id"] = sample_ids[0]
            st.last_sample_id = sample_ids[0]
        elif "sample_id" in REQUIRED_SLOTS[intent] and "sample_id" not in slots and e.near_miss_sample_ids:
            typed, suggestion = e.near_miss_sample_ids[0]
            frame.awaiting = "sample_id"
            return self._reply(nlg.unreadable_sample_id(typed, suggestion), intent)
        elif ("sample_id" in REQUIRED_SLOTS[intent] and "sample_id" not in slots and e.code_like_terms
              and not (e.pronoun_ref and st.last_sample_id)):
            frame.awaiting = "sample_id"
            return self._reply(nlg.unrecognised_code(e.code_like_terms[0]), intent)
        elif ("sample_id" in REQUIRED_SLOTS[intent] and "sample_id" not in slots and e.pronoun_ref
              and st.last_sample_id and intent != "register_sample"):  # "it" cannot name a sample that does not exist yet
            slots["sample_id"] = st.last_sample_id

        if intent in HOLDER_LOOKUP_INTENTS and "sample_id" not in slots:
            problem = self._sample_from_holder(frame, parse)
            if problem is not None:
                return problem

        if intent in ("transfer_custody", "register_sample"):
            seals = list(dict.fromkeys(e.seal_ids))
            if intent == "register_sample":
                seals += [s for s in e.new_seal_ids if s not in seals]  # "sealed with" can read like a re-seal
            if len(seals) > 1:
                return self._reply(nlg.multiple_seals(), intent)
            if seals:
                slots["seal_id"] = seals[0]
            if intent == "transfer_custody" and e.new_seal_ids:
                slots["new_seal_id"] = e.new_seal_ids[0]
        if intent == "register_sample" and e.site_codes:
            slots["site_code"] = e.site_codes[0]
        if intent in ("approve_request", "reject_request") and e.request_ids:
            slots["request_id"] = e.request_ids[0]
        return self._assign_custodians(frame, parse, correcting)

    def _sample_from_holder(self, frame: Frame, parse: Parse) -> Optional[BotReply]:
        """"Status of the sample held by Anna": find the sample through its holder instead of asking for an ID."""
        holders = list(dict.fromkeys(m.custodian_id for m in parse.entities.custodians if m.custodian_id))
        if len(holders) != 1:
            return None
        result = self._tools.list_samples(holders[0])
        if not result.succeeded:
            return self._reply(nlg.render_result(result), frame.intent, (result,))
        sample_ids = [row["sample_id"] for row in result.data["samples"]]
        name = result.data["holder_name"]
        if not sample_ids:
            self.state.frame = None
            return self._reply(nlg.holder_none(name), frame.intent, (result,))
        if len(sample_ids) == 1:
            frame.slots["sample_id"] = self.state.last_sample_id = sample_ids[0]
            frame.note = nlg.holder_resolved(name, sample_ids[0])
            return None
        frame.awaiting = "sample_id"
        return self._reply(nlg.holder_many(name, sample_ids), frame.intent, (result,))

    def _assign_custodians(self, frame: Frame, parse: Parse, correcting: bool = False) -> Optional[BotReply]:
        slots_for = CUSTODIAN_SLOTS.get(frame.intent, ())
        if not slots_for:
            return None
        ambiguous: Optional[tuple[str, tuple[str, ...]]] = None
        claims: dict[str, list[str]] = {}
        uncued = []
        for mention in parse.entities.custodians:
            slot = CUE_SLOT.get((frame.intent, mention.cue)) if mention.cue else None
            if slot is None:
                uncued.append(mention)
            elif mention.custodian_id:
                claims.setdefault(slot, []).append(mention.custodian_id)
            elif ambiguous is None:
                ambiguous = (slot, mention.candidates)
        for slot, ids in claims.items():
            distinct = tuple(dict.fromkeys(ids))
            if len(distinct) > 1 and ambiguous is None:  # "to Ben and Priya": one receiver is expected, so ask which
                self.state.pending = Pending("pick_custodian", {"slot": slot, "candidates": list(distinct), "lead": nlg.multiple_for_slot(slot)})
                return self._reply(nlg.pick_custodian(self._custodians(distinct), nlg.multiple_for_slot(slot)), frame.intent)
            frame.slots[slot] = distinct[0]
        for mention in uncued:
            order = ([frame.awaiting] if frame.awaiting in slots_for else []) + list(slots_for)
            slot = next((s for s in order if s not in frame.slots), None)
            if slot is None and correcting:
                slot = CORRECTION_SLOT.get(frame.intent)
            if slot is None:
                continue
            if mention.custodian_id:
                frame.slots[slot] = mention.custodian_id
            elif ambiguous is None:
                ambiguous = (slot, mention.candidates)
        if ambiguous is None:
            return None
        slot, candidates = ambiguous
        self.state.pending = Pending("pick_custodian", {"slot": slot, "candidates": list(candidates)})
        return self._reply(nlg.pick_custodian(self._custodians(candidates)), frame.intent)

    def _advance(self, frame: Frame, prefix: str = "") -> BotReply:
        st, slots = self.state, frame.slots
        if frame.intent == "transfer_custody" and "sample_id" in slots and slots["sample_id"] != frame.checked_sample:
            lookup = self._tools.get_status(slots["sample_id"])
            if not lookup.succeeded:  # fail fast instead of collecting details for a sample that cannot be used
                slots.pop("sample_id")
                frame.awaiting = "sample_id"
                return self._reply(
                    f"{prefix}{nlg.render_result(lookup)}\n{nlg.ask_slot('sample_id', st.last_sample_id)}",
                    frame.intent, (lookup,),
                )
            frame.checked_sample = slots["sample_id"]

        if frame.intent == "register_sample" and "sample_id" in slots and slots["sample_id"] != frame.checked_sample:
            lookup = self._tools.get_status(slots["sample_id"])
            if lookup.succeeded:  # the ID is taken: say so now instead of after every other detail has been collected
                taken = slots.pop("sample_id")
                frame.awaiting = "sample_id"
                text = f"{nlg.already_registered(taken)} {nlg.ask_slot('sample_id', st.last_sample_id, frame.intent)}"
                return self._reply(text, frame.intent, (lookup,))
            if lookup.code == "NOT_FOUND":
                frame.checked_sample = slots["sample_id"]

        if frame.intent == "transfer_custody" and slots.get("from_id") and slots.get("from_id") == slots.get("to_id"):
            name = self._directory[slots["from_id"]].name if slots["from_id"] in self._directory else slots["from_id"]
            slots.pop("to_id")  # keep the rest; only the receiver is wrong
            frame.awaiting = "to_id"
            return self._reply(prefix + nlg.same_person(name), frame.intent)

        missing = [s for s in REQUIRED_SLOTS[frame.intent] if s not in slots]
        if missing:
            frame.awaiting = missing[0]
            return self._reply(prefix + nlg.ask_slot(missing[0], st.last_sample_id, frame.intent), frame.intent)
        frame.awaiting = None
        if frame.intent in CONFIRMED_INTENTS:
            names = {cid: c.name for cid, c in self._directory.items()}
            summary = nlg.confirm_summary(frame.intent, slots, names)
            st.pending = Pending("confirm", {"summary": summary})
            return self._reply(prefix + summary, frame.intent)
        return self._execute(frame, prefix)

    def _execute(self, frame: Frame, prefix: str = "") -> BotReply:
        st, s = self.state, frame.slots
        calls = {
            "transfer_custody": lambda: self._tools.transfer_custody(
                s["sample_id"], s["from_id"], s["to_id"], s["seal_id"], s.get("new_seal_id")),
            "register_sample": lambda: self._tools.register_sample(
                s["sample_id"], s["site_code"], s["collector_id"], s["seal_id"]),
            "get_status": lambda: self._tools.get_status(s["sample_id"]),
            "get_history": lambda: self._tools.get_history(s["sample_id"]),
            "approve_request": lambda: self._tools.decide_request(s["request_id"], s["approver_id"], True),
            "reject_request": lambda: self._tools.decide_request(s["request_id"], s["approver_id"], False),
            "list_pending": self._tools.list_pending,
            "list_samples": lambda: self._tools.list_samples(s.get("holder_id")),
        }
        result = calls[frame.intent]()
        sample_id = result.data.get("sample_id") or s.get("sample_id")
        if sample_id:
            st.last_sample_id = sample_id
        st.frame, st.pending = None, None
        if frame.intent == "transfer_custody":
            refused = result.status is ToolStatus.FAILED and result.code in RETRY_DROPS
            st.last_failed = (dict(s), result.code) if refused else None
        return self._reply(prefix + nlg.render_result(result), frame.intent, (result,))

    def _supplies_retry_detail(self, parse: Parse) -> bool:
        """Does this message carry the corrected detail (new seal, or a new name) for the refused transfer?"""
        dropped = RETRY_DROPS[self.state.last_failed[1]]
        e = parse.entities
        return bool(e.seal_ids or e.new_seal_ids) if dropped == "seal_id" else bool(e.custodians)

    def _is_retry(self, parse: Parse) -> bool:
        """"Try again", or just the corrected seal/name sent on its own right after a refusal."""
        asks_retry = _RETRY_RE.search(parse.text) is not None and len(parse.text.split()) <= 8
        return asks_retry or (parse.entity_only and self._supplies_retry_detail(parse))

    def _retry_failed(self, parse: Parse) -> BotReply:
        """"Try again" after a refused transfer: reuse every detail except the one the rule rejected."""
        st = self.state
        slots, code = st.last_failed
        supplied = self._supplies_retry_detail(parse)  # must be read before last_failed is cleared
        st.last_failed = None
        dropped = RETRY_DROPS[code]
        frame = Frame("transfer_custody", {k: v for k, v in slots.items() if k != dropped})
        st.frame = frame
        return self._continue_frame(frame, parse, nlg.retrying(dropped, supplied))

    def _entity_only(self, parse: Parse) -> BotReply:
        e, st = parse.entities, self.state
        if not e.sample_ids and e.near_miss_sample_ids:
            typed, suggestion = e.near_miss_sample_ids[0]
            return self._reply(nlg.unreadable_sample_id(typed, suggestion), "entity_only")
        if not e.sample_ids and not e.custodians and not e.request_ids and e.code_like_terms:
            return self._reply(nlg.unrecognised_code(e.code_like_terms[0]), "entity_only")
        if e.sample_ids:
            st.last_sample_id = e.sample_ids[0]
            subject = e.sample_ids[0]
        elif e.custodians:
            subject = ", ".join(m.text for m in e.custodians)
        elif e.request_ids:
            subject = f"request #{e.request_ids[0]}"
        else:
            subject = "that"
        return self._reply(nlg.entity_only_prompt(subject), "entity_only")

    # ---- helpers ----------------------------------------------------------

    def _load_directory(self) -> list[Custodian]:
        result = self._tools.custodian_directory()
        if not result.succeeded:
            raise BackendUnavailable(result)
        return result.data["custodians"]

    def _custodians(self, ids) -> list[Custodian]:
        return [self._directory[i] for i in ids if i in self._directory]

    def _reply(self, text: str, intent: str, results: tuple[ToolResult, ...] = ()) -> BotReply:
        last = results[-1] if results else None
        _log.info("reply", extra={
            "session_id": self.session_id, "turn": self.state.turn, "intent": intent,
            "status": last.status.value if last else None, "code": last.code if last else None,
        })
        return BotReply(text, intent, results)
