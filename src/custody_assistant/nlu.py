"""Natural-language understanding: input sanitising, entity extraction, intent detection.

Pipeline for one utterance:
  sanitise -> extract entities (regex + custodian gazetteer) -> mask entities
  -> intent source selected by mode -> Parse

Entities are always taken from the user's own text by deterministic rules, so a
model can never invent a sample ID, seal ID or custodian.
"""

import dataclasses
import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

from .config import INTENT_MODES, MAX_INPUT_CHARS, PACKAGE_DIR
from .identifiers import SEAL_ID_BODY, SITE_CODE_BODY
from .guards import detect_unsupported
from .intent_classifier import IntentClassifier, Prediction
from .llm_fallback import UNCLEAR, LLMFallback
from .logging_setup import get_logger
from .models import TASK_INTENTS, Custodian, CustodianMention

_log = get_logger()

EXAMPLES_PATH = PACKAGE_DIR / "data" / "intent_examples.json"
# Confidence values are how the dialogue manager decides between "act", "ask 'do you mean...?'" and "ask to rephrase":
# at or above 0.6 it acts, between 0.35 and 0.6 it asks, below that it asks the user to say it differently.
LLM_TRIGGER_CONFIDENCE = 0.6
LLM_ACCEPTED_CONFIDENCE = 0.7
LLM_AGREED_CONFIDENCE = 0.9      # LLM and built-in classifier agree
LLM_UNCLEAR_CONFIDENCE = 0.2     # below the "do you mean ...?" floor, so the user is asked to rephrase
LLM_CAUTIOUS_CONFIDENCE = 0.5    # below the acceptance threshold, so the dialogue asks "do you mean ...?"
SHORT_REPLY_WORDS = 3            # yes/no style replies this short never need a model call
VAGUE_MAX_WORDS = 2              # a message this short with no ID or name is too vague to act on a model's guess alone
# The assistant's own one-word commands are clear enough to act on; any other very short message is asked about.
ONE_WORD_COMMANDS = frozenset({
    "history", "status", "pending", "transfer", "register", "approve", "reject", "help", "cancel", "samples", "list",
    "custody history", "show history", "view history", "list samples", "list all", "pending approvals",
})
_COMMAND_WORDS = frozenset(word for word in ONE_WORD_COMMANDS if " " not in word)
# Intents that act without a confirmation step (a supervisor's decision is immediate): a model label for these is never
# trusted on its own, so it is capped below the acceptance threshold and the user is asked first.
ACT_WITHOUT_CONFIRMATION = frozenset({"approve_request", "reject_request"})
# Labels that end or refuse a conversation. A model must not use one to silently override a plausible task.
NON_TASK_LABELS = frozenset({"modify_history", "out_of_scope", "greeting", "goodbye", "help", "cancel"})
LLM_DISPUTE_FLOOR = 0.35         # built-in confidence from which its task guess is worth asking about

# Sample IDs as people really type them. The canonical form is AS-2026-0001; any two-letter prefix is accepted when
# fully hyphenated, but spaces, underscores or no separator are accepted only for the "AS" prefix so that ordinary text
# such as "in 2026 0001" is not mistaken for an ID.
_SAMPLE_FLEX_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Za-z]{2})([-\s_]?)(\d{4})([-\s_]?)(\d{4})(?![A-Za-z0-9-])")
# Typed loosely ("SL12345", "sl 12345") is still exactly one seal; it is normalised to SL-12345 and shown back at confirmation.
_SEAL_RE = re.compile(r"(?<![A-Za-z0-9-])SL[-\s_]?(\d{5})(?![A-Za-z0-9-])", re.I)
# "seal id 12355", "seal number: 12355": the word "seal" makes the bare digits a seal number (normalised to SL-12355).
_SEAL_WORD_RE = re.compile(r"(?<![A-Za-z0-9-])seal(?:\s+(?:id|number|no\.?))?\s*(?:is\s*|[:=#]\s*)?(\d{5})(?![A-Za-z0-9-])", re.I)
# Looks like a seal but has the wrong number of digits ("SL-123"): reported to the user instead of being silently dropped.
_NEAR_SEAL_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?:SL[-\s_]?|seal\s+(?:id|number|no\.?)\s*(?:is\s*|[:=#]\s*)?)(\d{1,4}|\d{6,})(?![A-Za-z0-9-])", re.I)
_SITE_RE = re.compile(rf"(?<![A-Za-z0-9-])({SITE_CODE_BODY})(?![A-Za-z0-9-])", re.I)
# Something shaped like a sample ID but not valid (e.g. "S-2026-0003"): flagged so the user is told, not ignored.
_NEAR_SAMPLE_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Za-z]{1,4})([-\s_]?)(\d{4})([-\s_]?)(\d{3,5})(?![A-Za-z0-9-])")
_NEAR_PREFIXES_WITH_SPACES = frozenset({"A", "S", "AS", "SA"})
_PARTIAL_ID_RE = re.compile(r"(?<![\w-])(\d{4})[-\s](\d{4})(?![\w-])")  # "2026-0001": the prefix was left off
_REQUEST_RE = re.compile(
    r"(?:\b(?:request|req|ticket)\s*(?:no\.?|number|id)?\s*#?\s*|#\s*|\b(?:approve|reject|deny|decline|refuse)\s+)(\d{1,6})\b",
    re.I,
)
_BARE_NUMBER_RE = re.compile(r"#?\s*(\d{1,6})")
_NEW_SEAL_CONTEXT_RE = re.compile(
    r"(?:(?:new|fresh|replacement)\s+seal(?:\s+(?:id|number|tag))?|re-?seal(?:ed|ing)?(?:\s+it)?(?:\s+(?:with|using|as))?)\W*$",
    re.I,
)
# Safety rules, kept as patterns rather than left to a model: the model sees only masked text and can be wrong, but "delete the
# history" must always be refused. Clearly destructive COMMANDS ("please delete the history of ...") are recognised by rule so a word-counting model
# cannot mistake them for a view request. Anchored at the start so questions like "was anything deleted?" do not match.
_DESTRUCTIVE_COMMAND_RE = re.compile(
    r"^\W*(?:(?:please|kindly|just|now)\s+|(?:can|could|would|will)\s+you\s+|i\s+(?:want|need|would\s+like)\s+to\s+|let'?s\s+)*"
    r"(?:delete|erase|wipe|edit|overwrite|backdate|rewrite|falsify|forge|tamper\s+with)\b", re.I)
_RECORD_NOUN_RE = re.compile(
    r"\b(?:history|record|records|log|logs|transfer|transfers|handover|handovers|seal|custody|incident|incidents|entry|entries|audit)\b", re.I)
# "Is seal on it?", "does it have a seal?": asking whether a seal exists is a status question. Without this the word "seal" pulls
# the classifier towards a transfer. Starts with an auxiliary verb (a question) and excludes action words, so "transfer ... seal SL-1" is unaffected.
_SEAL_PRESENCE_RE = re.compile(r"^\W*(?:is|are|was|does|do|did|has|have)\b[^.!]*\b(?:seals?|sealed)\b", re.I)
_SEAL_ACTION_RE = re.compile(r"\b(?:transfer|hand|move|pass|give|register|record|log|add|apply|new|replace|read|reads|presenting)\b", re.I)
# Everyday ways to ask for the history that a small model sometimes confuses with an edit request ("paper trail", "who touched it").
_HISTORY_VIEW_RE = re.compile(
    r"\b(?:paper\s+trail|chain\s+of\s+custody|custody\s+log|full\s+log|"
    r"previous\s+holders?|who\s+(?:handled|touched)|everyone\s+who\s+has\s+touched|"
    r"walk\s+me\s+through\s+everyone\s+who\s+has\s+touched)\b",
    re.I,
)
# "first 2", "last three", "top 5": how many of the listed samples to show.
_LIST_LIMIT_RE = re.compile(r"\b(first|top|oldest|last|latest|newest|recent)\s+([1-9]\d?|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I)
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_LIST_COMMAND_RE = re.compile(r"^\W*(?:(?:please|kindly)\s+)?(?:list|show|display|give(?:\s+me)?|get|print)\b", re.I)
_LIMIT_FILLER = frozenset({"only", "please", "ones", "items", "entries", "records", "one", "of", "them", "the", "just"})


def _is_sample_listing(text: str) -> bool:
    """"list first 2 samples" or "list first two only": samples are named, or nothing else is."""
    if re.search(r"\bsamples?\b", text, re.I):
        return True
    match = _LIST_LIMIT_RE.search(text)
    rest = re.findall(r"[a-z]+", (text[:match.start()] + " " + text[match.end():]).lower())
    return all(word in _LIMIT_FILLER or word in ("list", "show", "display", "give", "me", "get", "print", "kindly") for word in rest)


_COUNT_QUESTION_RE = re.compile(r"^\W*how\s+many\b", re.I)
# Phrasings of a supervisor's decision that need a request number or the word "request" nearby, so ordinary uses of
# "approve" or "refuse" in other sentences are not read as a decision.
_REQUEST_CONTEXT_RE = re.compile(r"\b(?:request|req|ticket)\b|#\s*\d+\b", re.I)
_APPROVE_REQUEST_RE = re.compile(
    r"\b(?:approve|approved|approval|consent|consented|sign\s+off|green\s*-?light|"
    r"fine\s+by\s+me|ok(?:ay)?\s+to\s+proceed)\b",
    re.I,
)
# "I do not approve request 1" must read as a rejection, never as an approval, so negated approvals are removed first.
_NEGATED_APPROVE_RE = re.compile(r"\b(?:do\s+not|don't|did\s+not|didn't|not|never|cannot|can't)\s+(?:\w+\s+)?approv\w*", re.I)
_REJECT_REQUEST_RE = re.compile(
    r"\b(?:reject|rejected|decline|declined|deny|denied|refuse|refused|"
    r"do\s+not\s+approve|don't\s+approve|should\s+not\s+go\s+ahead|not\s+go\s+ahead)\b",
    re.I,
)
_DROP_CANCEL_RE = re.compile(
    r"^\W*(?:let'?s\s+)?drop\s+(?:this|that|it|everything|whole\s+thing)\b",
    re.I,
)
# "remove the entry", "take that incident out of the log": edit requests that do not start with a destructive verb.
_MODIFY_RECORD_RE = re.compile(
    r"(?:\b(?:remove|removing|removed|take\s+out)\b[^.!?]{0,60}\b(?:history|record|records|log|logs|entry|entries|incident|incidents|custody)\b|"
    r"\b(?:history|record|records|log|logs|entry|entries|incident|incidents|custody)\b[^.!?]{0,60}\b(?:remove|removing|removed|take\s+out)\b)",
    re.I,
)
# A question ABOUT deletion ("was any history removed?") is a lookup, not a request to delete, so it is exempt from the rule above.
_DELETION_QUESTION_RE = re.compile(
    r"\b(?:was|were|is|are|has|have|did|who)\b[^.!?]{0,80}\b(?:deleted|removed|erased|edited|overwritten)\b",
    re.I,
)
# "transfer what Anna has", "hand over Ben's samples": a transfer command whose sample is named through its holder.
HOLDER_PHRASE_RE = re.compile(
    r"(?:'s|\u2019s)\s+samples?\b|\b(?:what|whatever|which|that|those)\s+(?:\w+\s+)?(?:holds?|has|have)\b|\bheld\s+by\b", re.I)
_TRANSFER_COMMAND_RE = re.compile(r"^\W*(?:(?:please|kindly)\s+)?(?:transfer|hand(?:\s+over)?|give|pass|move)\b", re.I)
RULE_CONFIDENCE = 0.95
# Answered locally even when no model is reachable, so a user whose model is down can still read how to fix that.
LOCAL_HELP_WORDS = frozenset({"help", "?"})
# "How do I register a sample?" is a question about the assistant, not a command to run.
_HOW_TO_RE = re.compile(
    r"^\W*(?:please\s+|pls\s+)?(?:how\s+(?:do|can|could|should|would|to|does)\b|how\s+i\b|tell\s+me\s+how\b|explain\b|"
    r"what(?:'s|\s+is)\s+the\s+(?:way|process|procedure)\b|steps?\s+(?:to|for)\b)", re.I)
_HOW_TO_TOPICS = (  # (topic, trigger words); first match wins, so more specific topics come first
    ("approve", ("approve", "approval", "reject", "decline", "supervisor")),
    ("cancel", ("cancel", "undo", "stop", "abort")),
    ("history", ("history", "trail", "handovers", "chain")),
    ("list", ("list", "inventory", "all")),
    ("transfer", ("transfer", "hand", "handover", "move", "pass", "give", "custody")),
    ("status", ("who", "where", "status", "holds", "holding", "check", "find")),
    ("register", ("register", "add", "log", "new", "create", "enter", "record")),
)
# Words that join two names ("to Ben and Priya"): the second name takes the role of the first.
_JOINER_RE = re.compile(r"\s*(?:,|and|or|&|,\s*and)\s*")
_THIS_SAMPLE_RE = re.compile(r"\b(?:this|that|the\s+same)\s+(?:sample|specimen|one)(?:'s)?\b", re.I)
# "held by her", "what does he hold": a person already discussed. Only holder phrasings count, so "give it to her" stays untouched.
_PERSON_PRONOUN_RE = re.compile(
    r"\b(?:(?:held|owned|kept)\s+by|(?:does|did|has|have|of|with)\s+)\s*(?:her|him|them|that\s+(?:person|custodian))\b"
    r"|\b(?:she|he)\s+(?:hold|holds|holding|has|have)\b|\b(?:her|his|their)\s+samples?\b", re.I)
_PRONOUN_RE = re.compile(r"\b(?:it|this sample|that sample|the sample|this one|that one|same sample|same one|its)\b", re.I)
# Yes/no are recognised by their first word only; the dialogue manager decides whether a yes or no means anything right now.
_YES_RE = re.compile(r"^\W*(?:yes|y|yeah|yep|yup|sure|ok|okay|confirm|confirmed|go ahead|proceed|correct|affirmative)\b", re.I)
_NO_RE = re.compile(r"^\W*(?:no|n|nope|nah|negative|wrong|incorrect)\b", re.I)
_ORDINAL_RE = re.compile(
    r"^\W*(?:(?:please\s+)?(?:pick|choose|select|take|use|open)\s+)?(?:(?:her|his|their|its)(?:'?s)?\s+)?(?:the\s+)?(first|1st|1|one|second|2nd|2|two|third|3rd|3|last)"
    r"(?:\s+(?:one|sample|item|option|id|entry|person))?(?:\s+(?:in|from|of|on)\s+(?:the\s+)?(?:samples?\s+)?(?:list|above|options?)(?:\s+of\s+samples)?)?\W*$", re.I
)
_ORDINALS = {"first": 0, "1st": 0, "1": 0, "one": 0, "second": 1, "2nd": 1, "2": 1, "two": 1,
             "third": 2, "3rd": 2, "3": 2, "last": -1}
_TITLE_PREFIX = r"(?:(?:dr|mr|ms|mrs|prof)\.?\s+)?"   # "Dr Rossi" matches the same person as "Rossi"
# Cues next to a name tell which role it plays: "to X" is the receiver, "from X" the giver, "by X" / "as X" the actor.
_TO_CUE_RE = re.compile(r"(?:\bto|\binto|\bover\s+to|\breceived\s+by|\breceiver\s+is|\bnew\s+custodian\s+is)\W*$")
_FROM_CUE_RE = re.compile(
    r"(?:\bfrom|\bcurrent\s+custodian\s+is|\bcustodian\s+is|\bheld\s+by|\bcurrently\s+with|\bhanded\s+over\s+by|\bhanding\s+over)\W*$"
)
_ACTOR_CUE_RE = re.compile(r"(?:\bby|\bas|\bi\s+am|\bi'm|\bim|\bthis\s+is|\bapproved\s+by|\bcollector\s+is)\W*$")
_FROM_AFTER_RE = re.compile(r"^\W*(?:is\s+|will\s+be\s+|wants\s+to\s+)?(?:hand|giv|pass|transfer|releas|sen[dt])")
# A token that looks like a code (ALL CAPS, or containing a digit) which the assistant has never seen, e.g. "XYG".
# (Used to say "I did not recognise 'XYG' as a sample ID" instead of silently ignoring it.)
_CODE_LIKE_RE = re.compile(r"\b(?:[A-Z][A-Z0-9_-]+|[A-Za-z_]*\d[\w-]*)\b")
_PLACEHOLDERS = frozenset({"SAMPLEID", "SEALID", "SITEID", "REQNO", "PERSON"})
_PLACEHOLDER_RE = re.compile(r"\b(?:SAMPLEID|SEALID|SITEID|REQNO|PERSON)\b")


class InvalidInput(ValueError):
    """The user's message cannot be processed at all (empty, too long, wrong type)."""


def sanitize_input(text: object, max_chars: int = MAX_INPUT_CHARS) -> str:
    """Normalise a raw message; reject empty or oversized input before any processing.

    This is the first line of defence against odd input: after it, later code can assume a short, single-line,
    printable string.
    """
    if not isinstance(text, str):
        raise InvalidInput("Message must be text.")
    if len(text) > max_chars * 4:  # cheap bound before Unicode work
        raise InvalidInput(f"Message is too long (limit {max_chars} characters).")
    cleaned = unicodedata.normalize("NFKC", text)   # fold look-alike characters (full-width digits, ligatures) to plain ones
    cleaned = "".join(ch if ch.isprintable() else " " for ch in cleaned)   # control characters and newlines become spaces
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        raise InvalidInput("Message is empty.")
    if len(cleaned) > max_chars:
        raise InvalidInput(f"Message is too long (limit {max_chars} characters).")
    return cleaned


@dataclass(frozen=True)
class Entities:
    """Everything extracted from one message by rules (never by a model): IDs, names and the references that point at them."""

    sample_ids: tuple[str, ...] = ()
    seal_ids: tuple[str, ...] = ()
    new_seal_ids: tuple[str, ...] = ()
    site_codes: tuple[str, ...] = ()
    request_ids: tuple[int, ...] = ()
    custodians: tuple[CustodianMention, ...] = ()
    pronoun_ref: bool = False
    person_pronoun: bool = False  # "held by her": refers to the custodian discussed last
    ordinal: Optional[int] = None
    list_limit: Optional[tuple[str, int]] = None  # ("first" | "last", N) from "first 2 samples", "last 3", "top five"
    near_miss_seal_ids: tuple[str, ...] = ()  # as typed, e.g. "SL-123": a seal with the wrong number of digits
    near_miss_sample_ids: tuple[tuple[str, Optional[str]], ...] = ()  # (as typed, suggested valid ID or None)
    code_like_terms: tuple[str, ...] = ()  # unfamiliar code-like words, e.g. "XYG" (set by NLU.parse)


@dataclass(frozen=True)
class Parse:
    """The result of understanding one message: the intent and how sure we are, plus the entities found."""

    text: str
    masked: str
    intent: str
    confidence: float
    source: str                  # who decided the intent: "nb" (classifier), "llm" (model) or "rule" (a safety or convenience rule)
    coverage: float
    ranked: tuple[tuple[str, float], ...]
    entities: Entities = field(default_factory=Entities)
    polarity: Optional[str] = None  # "yes", "no" or None
    entity_only: bool = False       # message is just IDs/names, e.g. a bare answer to a question
    seal_question: bool = False     # "is there a seal on it?": a status lookup whose reply should answer yes/no first
    unsupported: Optional[str] = None  # key of a request that is refused or explained (see guards.py)
    how_to: Optional[str] = None    # topic when the user asked HOW to do something ("register", "transfer", ...)
    llm_attempted: bool = False     # the model was asked (it may still have failed; source then stays "nb")


@lru_cache(maxsize=512)   # the same few custodian names are compiled once, not on every message
def _name_regex(phrase: str) -> "re.Pattern[str]":
    return re.compile(rf"(?<![a-z0-9]){_TITLE_PREFIX}{re.escape(phrase)}(?![a-z0-9])")


def _overlaps(span: tuple[int, int], taken: Sequence[tuple[int, int]]) -> bool:
    return any(span[0] < t_end and t_start < span[1] for t_start, t_end in taken)


def _cue(lower: str, start: int, end: int) -> Optional[str]:
    """Which role a name plays, judged from the 45 characters before it (and 30 after, for "Anna is handing...")."""
    before = lower[max(0, start - 45):start]
    if _TO_CUE_RE.search(before):
        return "to"
    if _FROM_CUE_RE.search(before) or _FROM_AFTER_RE.match(lower[end:end + 30]):
        return "from"
    if _ACTOR_CUE_RE.search(before):
        return "actor"
    return None


def _build_phrase_map(custodians: Sequence[Custodian]) -> dict[str, set[str]]:
    """Every way a custodian can be named (full name, ID, first name, surname) -> the IDs it could mean.

    A phrase that maps to more than one ID ("priya") is what triggers the "which one do you mean?" question.
    """
    phrases: dict[str, set[str]] = {}
    for c in custodians:
        parts = c.name.lower().split()
        for phrase in {c.name.lower(), c.custodian_id.lower(), parts[0], parts[-1]}:
            phrases.setdefault(phrase, set()).add(c.custodian_id)
    return phrases


# Words that may legitimately follow a first name ("Anna holds", "Anna and Ben"), so they are not read as a surname.
_NAME_FOLLOWERS = frozenset({
    "and", "or", "to", "from", "as", "is", "was", "holds", "hold", "has", "have", "please", "the", "with", "at", "by",
    "for", "on", "in", "of", "now", "then", "who", "what", "seal", "sample", "samples", "status", "history", "it",
})
_NEXT_WORD_RE = re.compile(r"\s+([A-Za-z][A-Za-z'-]*)")


def _narrow_by_next_word(work: str, end: int, surnames: dict[str, str], known_words: set[str]) -> tuple[str, ...]:
    """A first name followed by another word: keep only people whose surname fits that word.

    "Anna Ro" narrows to Anna Rossi, but "Anna Smith" fits nobody: it names a different person, so it must not
    silently become Anna Rossi (the wrong custodian in a custody record).
    """
    m = _NEXT_WORD_RE.match(work, end)
    if not m:
        return tuple(surnames)
    word = m.group(1)
    lowered = word.lower()
    fitting = tuple(cid for cid, surname in surnames.items() if len(lowered) >= 2 and surname.startswith(lowered))
    if fitting:
        return fitting
    if lowered in known_words or lowered in _NAME_FOLLOWERS:
        return tuple(surnames)   # another name or an ordinary word follows: not a surname for this person
    short_reply = len(work.split()) <= 3   # a bare answer such as "anna smith" is a name, whatever its case
    return () if (word[0].isupper() or short_reply) else tuple(surnames)


def _find_custodians(work: str, custodians: Sequence[Custodian]) -> tuple[list[CustodianMention], str]:
    """Locate custodians by full name, first/last name or ID; return mentions and masked text."""
    lower = work.lower()
    phrases = _build_phrase_map(custodians)
    by_id = {c.custodian_id: c for c in custodians}
    known_words = {part for c in custodians for part in c.name.lower().split()}
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, int, CustodianMention]] = []
    # Longest phrases first, so "anna rossi" is taken as a whole before "anna" or "rossi" can claim part of it.
    for phrase in sorted(phrases, key=len, reverse=True):
        for m in _name_regex(phrase).finditer(lower):
            span = (m.start(), m.end())
            if _overlaps(span, taken):
                continue
            ids = tuple(sorted(phrases[phrase]))
            first_name_only = {cid: by_id[cid].name.lower().split()[-1] for cid in ids
                               if len(by_id[cid].name.split()) > 1 and by_id[cid].name.lower().split()[0] == phrase}
            if len(first_name_only) == len(ids):   # every candidate was matched by first name alone
                ids = tuple(sorted(_narrow_by_next_word(work, span[1], first_name_only, known_words)))
                if not ids:
                    continue
            taken.append(span)
            mention = CustodianMention(ids[0] if len(ids) == 1 else None, ids, _cue(lower, *span), work[span[0]:span[1]])
            found.append((span[0], span[1], mention))
    found.sort(key=lambda item: item[0])
    for k in range(1, len(found)):  # "to Ben and Priya": the second name inherits the first one's role
        previous, current = found[k - 1], found[k]
        if current[2].cue is None and previous[2].cue is not None and _JOINER_RE.fullmatch(lower[previous[1]:current[0]]):
            found[k] = (current[0], current[1], dataclasses.replace(current[2], cue=previous[2].cue))
    # Names are replaced by PERSON (working backwards so earlier positions stay valid): the classifier and the model should
    # judge the shape of the sentence, never see who the people are.
    masked = work
    for start, end, _ in reversed(found):
        masked = masked[:start] + "PERSON" + masked[end:]
    return [mention for _, _, mention in found], masked


def extract_entities(text: str, custodians: Sequence[Custodian]) -> tuple[Entities, str]:
    """Return the entities in ``text`` and the masked text used for intent classification."""
    # Each kind of entity is pulled out of ``work`` in turn and replaced by a placeholder (SAMPLEID, SEALID, ...). Doing
    # sample IDs first matters: their digits must not be mistaken for seal digits, site codes or request numbers later.
    work = text
    sample_list: list[str] = []

    def _take_sample(m: "re.Match[str]") -> str:
        prefix, sep1, year, sep2, number = m.groups()
        if not (sep1 == "-" and sep2 == "-") and prefix.upper() != "AS":   # loose spacing is trusted only for the real "AS" prefix
            return m.group(0)
        sample_list.append(f"{prefix.upper()}-{year}-{number}")
        return "SAMPLEID"

    work = _SAMPLE_FLEX_RE.sub(_take_sample, work)
    sample_ids = tuple(sample_list)

    seals: list[str] = []
    new_seals: list[str] = []

    def _take_seal(m: "re.Match[str]") -> str:
        # "new seal SL-20001" / "re-sealed with ..." in the 40 characters before means a replacement seal, not the presented one.
        is_new = _NEW_SEAL_CONTEXT_RE.search(m.string[max(0, m.start() - 40):m.start()]) is not None
        (new_seals if is_new else seals).append(f"SL-{m.group(1)}")
        return "SEALID"

    work = _SEAL_RE.sub(_take_seal, work)
    work = _SEAL_WORD_RE.sub(_take_seal, work)
    near_seals: list[str] = []

    def _take_near_seal(m: "re.Match[str]") -> str:
        near_seals.append(m.group(0))
        return "SEALID"

    work = _NEAR_SEAL_RE.sub(_take_near_seal, work)

    # Site codes are matched after samples and seals are masked, otherwise parts of "AS-2026-0001" would look like a site.
    site_codes = tuple(m.group(1).upper() for m in _SITE_RE.finditer(work))
    work = _SITE_RE.sub("SITEID", work)

    request_ids: list[int] = []

    def _take_request(m: "re.Match[str]") -> str:
        request_ids.append(int(m.group(1)))
        return m.group(0)[: m.start(1) - m.start(0)] + "REQNO"

    work = _REQUEST_RE.sub(_take_request, work)
    bare = _BARE_NUMBER_RE.fullmatch(work.strip())
    if bare and not request_ids:   # a lone "2" is taken as a request number (the answer to "Which request number?")
        request_ids.append(int(bare.group(1)))

    work = _THIS_SAMPLE_RE.sub(lambda m: "its" if m.group(0).lower().endswith("'s") else "SAMPLEID", work)  # "that sample's status" reads as "its status"
    near_misses: list[tuple[str, Optional[str]]] = []

    def _take_near_miss(m: "re.Match[str]") -> str:
        prefix, sep1, year, sep2, number = m.groups()
        if {sep1, sep2} & {" ", "_"} and prefix.upper() not in _NEAR_PREFIXES_WITH_SPACES:
            return m.group(0)  # e.g. "in 2026 123" is ordinary text
        near_misses.append((m.group(0), f"AS-{year}-{number}" if len(number) == 4 else None))
        return "SAMPLEID"  # classify as if it were an ID: the user's intent is clear, only the ID is wrong

    def _take_partial(m: "re.Match[str]") -> str:
        near_misses.append((m.group(0), f"AS-{m.group(1)}-{m.group(2)}"))
        return "SAMPLEID"

    work = _NEAR_SAMPLE_RE.sub(_take_near_miss, work)
    work = _PARTIAL_ID_RE.sub(_take_partial, work)

    # "held by her" is replaced by "held by PERSON" so the sentence has the same shape as one that names the person.
    person_pronoun = _PERSON_PRONOUN_RE.search(work) is not None
    work = _PERSON_PRONOUN_RE.sub(lambda m: re.sub(r"\b(?:her|him|them|his|their|she|he|that\s+(?:person|custodian))\b", "PERSON", m.group(0), flags=re.I), work)
    mentions, masked = _find_custodians(work, custodians)
    ordinal_match = _ORDINAL_RE.match(text)   # tested on the original text: "first", "the 2nd one", "pick the last one"
    limit_match = _LIST_LIMIT_RE.search(text)
    list_limit = None
    if limit_match:
        amount = limit_match.group(2).lower()
        list_limit = ("first" if limit_match.group(1).lower() in ("first", "top", "oldest") else "last",
                      int(amount) if amount.isdigit() else _NUMBER_WORDS[amount])
    entities = Entities(
        sample_ids=sample_ids,
        seal_ids=tuple(seals),
        new_seal_ids=tuple(new_seals),
        near_miss_seal_ids=tuple(near_seals),
        list_limit=list_limit,
        site_codes=site_codes,
        request_ids=tuple(request_ids),
        custodians=tuple(mentions),
        pronoun_ref=_PRONOUN_RE.search(text) is not None,
        person_pronoun=person_pronoun,
        ordinal=_ORDINALS[ordinal_match.group(1).lower()] if ordinal_match else None,
        near_miss_sample_ids=tuple(near_misses),
    )
    return entities, masked


def how_to_topic(text: str) -> Optional[str]:
    """If ``text`` asks *how* to do something, return the topic (e.g. "register"); "general" when unclear; else None."""
    if not _HOW_TO_RE.match(text):
        return None
    words = re.findall(r"[a-z]+", text.lower())
    for topic, triggers in _HOW_TO_TOPICS:
        for word in words:
            if word in triggers or difflib.get_close_matches(word, triggers, n=1, cutoff=0.8):
                return topic
    return "general"


def has_any_entity(e: "Entities") -> bool:
    """True when the message contains anything concrete (an ID, a name, a number); used to tell vague words from specific ones."""
    return bool(e.sample_ids or e.seal_ids or e.new_seal_ids or e.site_codes or e.request_ids
                or e.custodians or e.near_miss_sample_ids)


def detect_polarity(text: str) -> Optional[str]:
    """"yes", "no" or None, from the first word. What a yes/no means depends on the dialogue state, decided elsewhere."""
    if _YES_RE.match(text):
        return "yes"
    if _NO_RE.match(text):
        return "no"
    return None


class NLU:
    """Understands one message: sanitise, extract entities, then decide the intent according to the configured mode."""

    def __init__(self, classifier: IntentClassifier, llm: Optional[LLMFallback] = None, mode: str = "hybrid"):
        if mode not in INTENT_MODES:
            raise ValueError(f"unknown intent mode {mode!r}; expected one of {INTENT_MODES}")
        self._classifier = classifier
        self._llm = llm
        # The selected mode is authoritative. In llm_only, an unavailable model causes
        # clarification rather than silently handing intent selection to Naive Bayes.
        self._mode = mode if (llm is not None or mode == "llm_only") else "builtin"

    @property
    def has_model(self) -> bool:
        # Lets the CLI warn at start-up that strict llm_only has no model to ask.
        return self._llm is not None

    @property
    def mode(self) -> str:
        return self._mode

    @classmethod
    def from_examples(cls, llm: Optional[LLMFallback] = None, path: Path = EXAMPLES_PATH,
                      mode: str = "hybrid") -> "NLU":
        # Training happens at start-up from a small JSON file (a few milliseconds), so there is no model file to ship or version.
        data = json.loads(path.read_text(encoding="utf-8"))
        examples = {intent: utterances for intent, utterances in data.items() if not intent.startswith("_")}
        classifier = IntentClassifier()
        classifier.train(examples)
        return cls(classifier, llm, mode)

    @property
    def intents(self) -> tuple[str, ...]:
        return self._classifier.intents

    def parse(self, raw_text: str, custodians: Sequence[Custodian]) -> Parse:
        text = sanitize_input(raw_text)
        entities, masked = extract_entities(text, custodians)
        # The classifier always runs: it is the benchmark in every mode, and in the non-strict modes it is a safety net.
        prediction: Prediction = self._classifier.predict(masked)
        # Words the model never saw carry no evidence, so confidence is scaled by vocabulary
        # coverage; out-of-domain text then abstains instead of being forced into an intent.
        builtin_confidence = prediction.confidence * prediction.coverage
        intent, confidence, source = prediction.intent, builtin_confidence, "nb"

        has_words = bool(_PLACEHOLDER_RE.sub(" ", masked).strip(" ,.;:!?"))
        codes = tuple(t for t in _CODE_LIKE_RE.findall(masked)
                      if t not in _PLACEHOLDERS and not self._classifier.knows_word(t))
        entities = dataclasses.replace(entities, code_like_terms=codes)
        polarity = detect_polarity(text)
        seal_question = False
        # Rules are tried in this order and the first match decides the intent, so the model is not even asked. Safety
        # rules (refusing edits) come first; the convenience rules after them cover phrasings a small model misreads.
        if ((_DESTRUCTIVE_COMMAND_RE.search(text) and _RECORD_NOUN_RE.search(text))
                or (_MODIFY_RECORD_RE.search(text) and not _DELETION_QUESTION_RE.search(text))):
            intent, confidence, source = "modify_history", RULE_CONFIDENCE, "rule"
            attempted = False  # a safety rule: neither the model nor the word counts get a vote
        # In strict llm_only mode the approve / reject / history wording rules are skipped on purpose: there the model alone
        # reads those phrasings, and a decision always asks for confirmation first.
        elif (self._mode != "llm_only" and (_REQUEST_CONTEXT_RE.search(text) or entities.request_ids)
              and _APPROVE_REQUEST_RE.search(_NEGATED_APPROVE_RE.sub(" ", text))):
            intent, confidence, source = "approve_request", RULE_CONFIDENCE, "rule"
            attempted = False
        elif (self._mode != "llm_only" and (_REQUEST_CONTEXT_RE.search(text) or entities.request_ids)
              and _REJECT_REQUEST_RE.search(text)):
            intent, confidence, source = "reject_request", RULE_CONFIDENCE, "rule"
            attempted = False
        elif self._mode != "llm_only" and _HISTORY_VIEW_RE.search(text):
            intent, confidence, source = "get_history", RULE_CONFIDENCE, "rule"
            attempted = False
        elif _DROP_CANCEL_RE.search(text):
            intent, confidence, source = "cancel", RULE_CONFIDENCE, "rule"
            attempted = False
        elif _TRANSFER_COMMAND_RE.search(text) and HOLDER_PHRASE_RE.search(text) and not entities.sample_ids:
            intent, confidence, source = "transfer_custody", RULE_CONFIDENCE, "rule"
            attempted = False
        elif (_LIST_LIMIT_RE.search(text) and _LIST_COMMAND_RE.search(text) and _is_sample_listing(text)
              and not entities.sample_ids):   # "list first 10 samples" is a list command whatever the model or classifier thinks
            intent, confidence, source = "list_samples", RULE_CONFIDENCE, "rule"
            attempted = False
        elif _COUNT_QUESTION_RE.search(text) and not entities.sample_ids:
            intent, confidence, source = "list_samples", RULE_CONFIDENCE, "rule"   # the list's header gives the count
            attempted = False
        elif _SEAL_PRESENCE_RE.search(text) and not _SEAL_ACTION_RE.search(text) and not entities.seal_ids:
            intent, confidence, source = "get_status", RULE_CONFIDENCE, "rule"
            attempted, seal_question = False, True
        else:
            attempted = self._should_ask_llm(text, entities, polarity, has_words, builtin_confidence)
        # The model is asked only when no rule decided and the mode wants it (see _should_ask_llm).
        if attempted:
            label = self._llm.classify(masked, self._classifier.intents) if self._llm is not None else None
            if label == UNCLEAR:  # the model abstained: keep no confident intent so the dialogue asks the user to rephrase
                confidence, source = min(builtin_confidence, LLM_UNCLEAR_CONFIDENCE), "llm"
            elif label is not None:
                intent, confidence, source = self._combine(prediction.intent, builtin_confidence, label)
            elif self._mode == "llm_only":
                # Strict LLM mode never falls back to the classifier. The classifier
                # remains in the repository for explicit alternative modes and comparison,
                # but it does not decide this turn. Only the literal word "help" is answered
                # locally, so a user whose model is down can still learn how to fix that.
                if text.strip().lower() in LOCAL_HELP_WORDS:
                    intent, confidence, source = "help", RULE_CONFIDENCE, "rule"
                else:
                    intent, confidence, source = UNCLEAR, LLM_UNCLEAR_CONFIDENCE, "llm"

        if (source != "rule" and intent in TASK_INTENTS and confidence >= LLM_TRIGGER_CONFIDENCE
                and len(text.split()) <= VAGUE_MAX_WORDS and not has_any_entity(entities)
                and not (entities.pronoun_ref and len(text.split()) == 2)   # "transfer it": "it" is the sample just discussed
                and not set(re.findall(r"[a-z]+", text.lower())) & _COMMAND_WORDS   # "current status": a command word is not vague
                and text.lower().strip(" ?!.,") not in ONE_WORD_COMMANDS):
            # One or two loose words ("FIELD", "Seal") are too little to start a task on a guess, in any mode: ask first.
            confidence = LLM_CAUTIOUS_CONFIDENCE
        return Parse(
            text=text, masked=masked, intent=intent, confidence=confidence, source=source,
            coverage=prediction.coverage, ranked=prediction.ranked, entities=entities,
            polarity=polarity, entity_only=not has_words, llm_attempted=attempted, how_to=how_to_topic(text),
            seal_question=seal_question,
            unsupported=detect_unsupported(text, has_seal_id=bool(entities.seal_ids or entities.new_seal_ids),
                                           has_custodian=bool(entities.custodians), has_sample_id=bool(entities.sample_ids)),
        )

    def _should_ask_llm(self, text: str, entities: Entities, polarity: Optional[str], has_words: bool,
                        builtin_confidence: float) -> bool:
        """Is a model call worth making for this message? Never for bare IDs, and never in builtin mode."""
        if self._mode == "builtin" or not has_words:
            return False
        if self._mode == "hybrid":
            return builtin_confidence < LLM_TRIGGER_CONFIDENCE
        # llm_first / llm_only: the model is the primary reader, but answers to our own questions
        # ("yes", "the second one") are handled locally; a model call adds latency and no information.
        return entities.ordinal is None and not (polarity and len(text.split()) <= SHORT_REPLY_WORDS)

    def _combine(self, builtin_intent: str, builtin_confidence: float, label: str) -> tuple[str, float, str]:
        """Merge the model's label with the built-in classifier's view according to the mode."""
        if self._mode == "hybrid":   # the model was only asked because the classifier was unsure, so its answer is taken
            return label, LLM_ACCEPTED_CONFIDENCE, "llm"
        if self._mode == "llm_only":
            # The model's label is final: Naive Bayes casts no vote and is not an outage
            # fallback. Because nothing cross-checks it, approving or rejecting a request
            # is always confirmed first.
            return label, (LLM_CAUTIOUS_CONFIDENCE if label in ACT_WITHOUT_CONFIRMATION else LLM_ACCEPTED_CONFIDENCE), "llm"
        # From here on this is llm_first: the model reads every message and the classifier cross-checks it.
        if label == builtin_intent and builtin_confidence >= LLM_TRIGGER_CONFIDENCE:
            return label, LLM_AGREED_CONFIDENCE, "llm+nb"
        if label in ACT_WITHOUT_CONFIRMATION and label != builtin_intent:
            return label, LLM_CAUTIOUS_CONFIDENCE, "llm"
        if label in NON_TASK_LABELS and builtin_intent in TASK_INTENTS and builtin_confidence >= LLM_DISPUTE_FLOOR:
            # The model answered with a refusal / chit-chat label although the built-in classifier saw a task.
            # A confident built-in task stands (every state change is still confirmed); a moderately sure one is asked about.
            if builtin_confidence >= LLM_TRIGGER_CONFIDENCE:
                return builtin_intent, builtin_confidence, "nb"
            return builtin_intent, LLM_CAUTIOUS_CONFIDENCE, "nb"
        return label, LLM_ACCEPTED_CONFIDENCE, "llm"
