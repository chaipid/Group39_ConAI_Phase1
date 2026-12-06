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
# Intents that act without a confirmation step: never let a disputed model label trigger them silently.
ACT_WITHOUT_CONFIRMATION = frozenset({"approve_request", "reject_request"})
# Labels that end or refuse a conversation. A model must not use one to silently override a plausible task.
NON_TASK_LABELS = frozenset({"modify_history", "out_of_scope", "greeting", "goodbye", "help", "cancel"})
LLM_DISPUTE_FLOOR = 0.35         # built-in confidence from which its task guess is worth asking about

# Sample IDs as people really type them. The canonical form is AS-2026-0001; any two-letter prefix is accepted when
# fully hyphenated, but spaces, underscores or no separator are accepted only for the "AS" prefix so that ordinary text
# such as "in 2026 0001" is not mistaken for an ID.
_SAMPLE_FLEX_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Za-z]{2})([-\s_]?)(\d{4})([-\s_]?)(\d{4})(?![A-Za-z0-9-])")
_SEAL_RE = re.compile(rf"(?<![A-Za-z0-9-])({SEAL_ID_BODY})(?![A-Za-z0-9-])", re.I)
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
# Clearly destructive COMMANDS ("please delete the history of ...") are recognised by rule so a word-counting model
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
_HISTORY_VIEW_RE = re.compile(
    r"\b(?:paper\s+trail|chain\s+of\s+custody|custody\s+log|full\s+log|"
    r"previous\s+holders?|who\s+(?:handled|touched)|everyone\s+who\s+has\s+touched|"
    r"walk\s+me\s+through\s+everyone\s+who\s+has\s+touched)\b",
    re.I,
)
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
_MODIFY_RECORD_RE = re.compile(
    r"(?:\b(?:remove|removing|removed|take\s+out)\b[^.!?]{0,60}\b(?:history|record|records|log|logs|entry|entries|incident|incidents|custody)\b|"
    r"\b(?:history|record|records|log|logs|entry|entries|incident|incidents|custody)\b[^.!?]{0,60}\b(?:remove|removing|removed|take\s+out)\b)",
    re.I,
)
_DELETION_QUESTION_RE = re.compile(
    r"\b(?:was|were|is|are|has|have|did|who)\b[^.!?]{0,80}\b(?:deleted|removed|erased|edited|overwritten)\b",
    re.I,
)
RULE_CONFIDENCE = 0.95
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
_JOINER_RE = re.compile(r"\s*(?:,|and|or|&|,\s*and)\s*")
_THIS_SAMPLE_RE = re.compile(r"\b(?:this|that|the\s+same)\s+(?:sample|specimen|one)(?:'s)?\b", re.I)
# "held by her", "what does he hold": a person already discussed. Only holder phrasings count, so "give it to her" stays untouched.
_PERSON_PRONOUN_RE = re.compile(
    r"\b(?:(?:held|owned|kept)\s+by|(?:does|did|has|have|of|with)\s+)\s*(?:her|him|them|that\s+(?:person|custodian))\b"
    r"|\b(?:she|he)\s+(?:hold|holds|holding|has|have)\b|\b(?:her|his|their)\s+samples?\b", re.I)
_PRONOUN_RE = re.compile(r"\b(?:it|this sample|that sample|the sample|this one|that one|same sample|same one|its)\b", re.I)
_YES_RE = re.compile(r"^\W*(?:yes|y|yeah|yep|yup|sure|ok|okay|confirm|confirmed|go ahead|proceed|correct|affirmative)\b", re.I)
_NO_RE = re.compile(r"^\W*(?:no|n|nope|nah|negative|wrong|incorrect)\b", re.I)
_ORDINAL_RE = re.compile(
    r"^\W*(?:the\s+)?(first|1st|1|one|second|2nd|2|two|third|3rd|3|last)(?:\s+one)?\W*$", re.I
)
_ORDINALS = {"first": 0, "1st": 0, "1": 0, "one": 0, "second": 1, "2nd": 1, "2": 1, "two": 1,
             "third": 2, "3rd": 2, "3": 2, "last": -1}
_TITLE_PREFIX = r"(?:(?:dr|mr|ms|mrs|prof)\.?\s+)?"
_TO_CUE_RE = re.compile(r"(?:\bto|\binto|\bover\s+to|\breceived\s+by|\breceiver\s+is|\bnew\s+custodian\s+is)\W*$")
_FROM_CUE_RE = re.compile(
    r"(?:\bfrom|\bcurrent\s+custodian\s+is|\bcustodian\s+is|\bheld\s+by|\bcurrently\s+with|\bhanded\s+over\s+by|\bhanding\s+over)\W*$"
)
_ACTOR_CUE_RE = re.compile(r"(?:\bby|\bas|\bi\s+am|\bi'm|\bim|\bthis\s+is|\bapproved\s+by|\bcollector\s+is)\W*$")
_FROM_AFTER_RE = re.compile(r"^\W*(?:is\s+|will\s+be\s+|wants\s+to\s+)?(?:hand|giv|pass|transfer|releas|sen[dt])")
# A token that looks like a code (ALL CAPS, or containing a digit) which the assistant has never seen, e.g. "XYG".
_CODE_LIKE_RE = re.compile(r"\b(?:[A-Z][A-Z0-9_-]+|[A-Za-z_]*\d[\w-]*)\b")
_PLACEHOLDERS = frozenset({"SAMPLEID", "SEALID", "SITEID", "REQNO", "PERSON"})
_PLACEHOLDER_RE = re.compile(r"\b(?:SAMPLEID|SEALID|SITEID|REQNO|PERSON)\b")


class InvalidInput(ValueError):
    """The user's message cannot be processed at all (empty, too long, wrong type)."""


def sanitize_input(text: object, max_chars: int = MAX_INPUT_CHARS) -> str:
    """Normalise a raw message; reject empty or oversized input before any processing."""
    if not isinstance(text, str):
        raise InvalidInput("Message must be text.")
    if len(text) > max_chars * 4:  # cheap bound before Unicode work
        raise InvalidInput(f"Message is too long (limit {max_chars} characters).")
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch if ch.isprintable() else " " for ch in cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        raise InvalidInput("Message is empty.")
    if len(cleaned) > max_chars:
        raise InvalidInput(f"Message is too long (limit {max_chars} characters).")
    return cleaned


@dataclass(frozen=True)
class Entities:
    sample_ids: tuple[str, ...] = ()
    seal_ids: tuple[str, ...] = ()
    new_seal_ids: tuple[str, ...] = ()
    site_codes: tuple[str, ...] = ()
    request_ids: tuple[int, ...] = ()
    custodians: tuple[CustodianMention, ...] = ()
    pronoun_ref: bool = False
    person_pronoun: bool = False  # "held by her": refers to the custodian discussed last
    ordinal: Optional[int] = None
    near_miss_sample_ids: tuple[tuple[str, Optional[str]], ...] = ()  # (as typed, suggested valid ID or None)
    code_like_terms: tuple[str, ...] = ()  # unfamiliar code-like words, e.g. "XYG" (set by NLU.parse)


@dataclass(frozen=True)
class Parse:
    text: str
    masked: str
    intent: str
    confidence: float
    source: str                  # "nb" or "llm"
    coverage: float
    ranked: tuple[tuple[str, float], ...]
    entities: Entities = field(default_factory=Entities)
    polarity: Optional[str] = None  # "yes", "no" or None
    entity_only: bool = False       # message is just IDs/names, e.g. a bare answer to a question
    unsupported: Optional[str] = None  # key of a request that is refused or explained (see guards.py)
    how_to: Optional[str] = None    # topic when the user asked HOW to do something ("register", "transfer", ...)
    llm_attempted: bool = False     # the model was asked (it may still have failed; source then stays "nb")


@lru_cache(maxsize=512)
def _name_regex(phrase: str) -> "re.Pattern[str]":
    return re.compile(rf"(?<![a-z0-9]){_TITLE_PREFIX}{re.escape(phrase)}(?![a-z0-9])")


def _overlaps(span: tuple[int, int], taken: Sequence[tuple[int, int]]) -> bool:
    return any(span[0] < t_end and t_start < span[1] for t_start, t_end in taken)


def _cue(lower: str, start: int, end: int) -> Optional[str]:
    before = lower[max(0, start - 45):start]
    if _TO_CUE_RE.search(before):
        return "to"
    if _FROM_CUE_RE.search(before) or _FROM_AFTER_RE.match(lower[end:end + 30]):
        return "from"
    if _ACTOR_CUE_RE.search(before):
        return "actor"
    return None


def _build_phrase_map(custodians: Sequence[Custodian]) -> dict[str, set[str]]:
    phrases: dict[str, set[str]] = {}
    for c in custodians:
        parts = c.name.lower().split()
        for phrase in {c.name.lower(), c.custodian_id.lower(), parts[0], parts[-1]}:
            phrases.setdefault(phrase, set()).add(c.custodian_id)
    return phrases


def _find_custodians(work: str, custodians: Sequence[Custodian]) -> tuple[list[CustodianMention], str]:
    """Locate custodians by full name, first/last name or ID; return mentions and masked text."""
    lower = work.lower()
    phrases = _build_phrase_map(custodians)
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, int, CustodianMention]] = []
    for phrase in sorted(phrases, key=len, reverse=True):
        for m in _name_regex(phrase).finditer(lower):
            span = (m.start(), m.end())
            if _overlaps(span, taken):
                continue
            taken.append(span)
            ids = tuple(sorted(phrases[phrase]))
            mention = CustodianMention(ids[0] if len(ids) == 1 else None, ids, _cue(lower, *span), work[span[0]:span[1]])
            found.append((span[0], span[1], mention))
    found.sort(key=lambda item: item[0])
    for k in range(1, len(found)):  # "to Ben and Priya": the second name inherits the first one's role
        previous, current = found[k - 1], found[k]
        if current[2].cue is None and previous[2].cue is not None and _JOINER_RE.fullmatch(lower[previous[1]:current[0]]):
            found[k] = (current[0], current[1], dataclasses.replace(current[2], cue=previous[2].cue))
    masked = work
    for start, end, _ in reversed(found):
        masked = masked[:start] + "PERSON" + masked[end:]
    return [mention for _, _, mention in found], masked


def extract_entities(text: str, custodians: Sequence[Custodian]) -> tuple[Entities, str]:
    """Return the entities in ``text`` and the masked text used for intent classification."""
    work = text
    sample_list: list[str] = []

    def _take_sample(m: "re.Match[str]") -> str:
        prefix, sep1, year, sep2, number = m.groups()
        if not (sep1 == "-" and sep2 == "-") and prefix.upper() != "AS":
            return m.group(0)
        sample_list.append(f"{prefix.upper()}-{year}-{number}")
        return "SAMPLEID"

    work = _SAMPLE_FLEX_RE.sub(_take_sample, work)
    sample_ids = tuple(sample_list)

    seals: list[str] = []
    new_seals: list[str] = []

    def _take_seal(m: "re.Match[str]") -> str:
        is_new = _NEW_SEAL_CONTEXT_RE.search(m.string[max(0, m.start() - 40):m.start()]) is not None
        (new_seals if is_new else seals).append(m.group(1).upper())
        return "SEALID"

    work = _SEAL_RE.sub(_take_seal, work)

    site_codes = tuple(m.group(1).upper() for m in _SITE_RE.finditer(work))
    work = _SITE_RE.sub("SITEID", work)

    request_ids: list[int] = []

    def _take_request(m: "re.Match[str]") -> str:
        request_ids.append(int(m.group(1)))
        return m.group(0)[: m.start(1) - m.start(0)] + "REQNO"

    work = _REQUEST_RE.sub(_take_request, work)
    bare = _BARE_NUMBER_RE.fullmatch(work.strip())
    if bare and not request_ids:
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

    person_pronoun = _PERSON_PRONOUN_RE.search(work) is not None
    work = _PERSON_PRONOUN_RE.sub(lambda m: re.sub(r"\b(?:her|him|them|his|their|she|he|that\s+(?:person|custodian))\b", "PERSON", m.group(0), flags=re.I), work)
    mentions, masked = _find_custodians(work, custodians)
    ordinal_match = _ORDINAL_RE.match(text)
    entities = Entities(
        sample_ids=sample_ids,
        seal_ids=tuple(seals),
        new_seal_ids=tuple(new_seals),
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
    return bool(e.sample_ids or e.seal_ids or e.new_seal_ids or e.site_codes or e.request_ids
                or e.custodians or e.near_miss_sample_ids)


def detect_polarity(text: str) -> Optional[str]:
    if _YES_RE.match(text):
        return "yes"
    if _NO_RE.match(text):
        return "no"
    return None


class NLU:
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
        return self._llm is not None

    @property
    def mode(self) -> str:
        return self._mode

    @classmethod
    def from_examples(cls, llm: Optional[LLMFallback] = None, path: Path = EXAMPLES_PATH,
                      mode: str = "hybrid") -> "NLU":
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
        if ((_DESTRUCTIVE_COMMAND_RE.search(text) and _RECORD_NOUN_RE.search(text))
                or (_MODIFY_RECORD_RE.search(text) and not _DELETION_QUESTION_RE.search(text))):
            intent, confidence, source = "modify_history", RULE_CONFIDENCE, "rule"
            attempted = False  # a safety rule: neither the model nor the word counts get a vote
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
        elif _SEAL_PRESENCE_RE.search(text) and not _SEAL_ACTION_RE.search(text) and not entities.seal_ids:
            intent, confidence, source = "get_status", RULE_CONFIDENCE, "rule"
            attempted = False
        else:
            attempted = self._should_ask_llm(text, entities, polarity, has_words, builtin_confidence)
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
                and text.lower().strip(" ?!.,") not in ONE_WORD_COMMANDS):
            # One or two loose words ("FIELD", "Seal") are too little to start a task on a guess, in any mode: ask first.
            confidence = LLM_CAUTIOUS_CONFIDENCE
        return Parse(
            text=text, masked=masked, intent=intent, confidence=confidence, source=source,
            coverage=prediction.coverage, ranked=prediction.ranked, entities=entities,
            polarity=polarity, entity_only=not has_words, llm_attempted=attempted, how_to=how_to_topic(text),
            unsupported=detect_unsupported(text, has_seal_id=bool(entities.seal_ids or entities.new_seal_ids),
                                           has_custodian=bool(entities.custodians)),
        )

    def _should_ask_llm(self, text: str, entities: Entities, polarity: Optional[str], has_words: bool,
                        builtin_confidence: float) -> bool:
        if self._mode == "builtin" or not has_words:
            return False
        if self._mode == "hybrid":
            return builtin_confidence < LLM_TRIGGER_CONFIDENCE
        # llm_first / llm_only: the model is the primary reader, but answers to our own questions
        # ("yes", "the second one") are handled locally; a model call adds latency and no information.
        return entities.ordinal is None and not (polarity and len(text.split()) <= SHORT_REPLY_WORDS)

    def _combine(self, builtin_intent: str, builtin_confidence: float, label: str) -> tuple[str, float, str]:
        """Merge the model's label with the built-in classifier's view according to the mode."""
        if self._mode == "hybrid":
            return label, LLM_ACCEPTED_CONFIDENCE, "llm"
        if self._mode == "llm_only":
            # The model's label is final: Naive Bayes casts no vote and is not an outage
            # fallback. Because nothing cross-checks it, approving or rejecting a request
            # is always confirmed first.
            return label, (LLM_CAUTIOUS_CONFIDENCE if label in ACT_WITHOUT_CONFIRMATION else LLM_ACCEPTED_CONFIDENCE), "llm"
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
