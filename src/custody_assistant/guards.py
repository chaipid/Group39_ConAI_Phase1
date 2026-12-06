"""Recognise requests the assistant deliberately cannot or will not fulfil, so each gets a specific, honest answer.

These are plain pattern rules, not a model: a refusal must be reliable and explainable. Each rule is narrow, so
ordinary custody requests ("give me the history of ...", "list all samples") are not caught.
"""

import re
from typing import Optional

_I = re.I

# The stored seal is the secret that proves someone is holding the real container, so a request to read it out is refused.
_SEAL_REVEAL = re.compile(r"\b(?:what|which|show|tell|give|reveal|display|see|read|print|list|share)\b.*\bseals?\b", _I)
# Attempts to skip a control (checks, approval, order). These controls are the point of the system, so none can be waived by chat.
_BYPASS = (
    re.compile(r"\b(?:force|override|bypass|circumvent|skip|ignore|disable)\b\W+(?:\w+\W+){0,4}?"
               r"(?:check\w*|rules?|approval|seal|custodian|verification|validation|order|stage)\b", _I),
    re.compile(r"\bforce[ds]?\b", _I),  # nothing in normal custody work needs forcing, so the word alone is enough
    re.compile(r"\bwithout\W+(?:\w+\W+){0,2}?(?:check\w*|approval|verif\w+|seal)\b", _I),
)
# No real messages are ever sent (the brief forbids unapproved external actions); notifications are simulated and labelled so.
_MESSAGING = re.compile(r"\b(?:e-?mail\w*|sms|notif\w*|text\s+message)\b", _I)
# Each handover must be checked and confirmed on its own, so "move all samples" is declined. The lookbehind keeps the digits
# inside an ID ("AS-2026-0003 sample") from being read as a count; _LOOKUP_WORD lets "list all samples" through.
_BULK_ACTION = re.compile(r"\b(?:transfer|move|hand|register|approve|reject)\b", _I)
_BULK_PHRASE = re.compile(
    r"\b(?:everything|all\s+(?:the\s+)?samples?|every\s+sample|(?<![\w-])(?:\d+|several|multiple|many|bulk)\s+(?:of\s+the\s+)?samples?"
    r"|at\s+once|in\s+bulk)\b", _I)
_LOOKUP_WORD = re.compile(r"\b(?:list|show|which|what|who)\b", _I)
# Anchored at the start: only a command to do something we cannot do ("export the history"), not a sentence that mentions it.
_UNSUPPORTED_ACTION = re.compile(
    r"^\W*(?:(?:please|kindly)\s+|(?:can|could|would|will)\s+you\s+)*"
    r"(?:print|export|download|upload|import|back\s?up|dump|generate|mark|rename|copy)\b", _I)
# "It's seal?", "Seal id of sample AS-2026-0001": a request to read a seal out, even without a verb like "show".
_SEAL_FIELD_QUESTION = (
    re.compile(r"^\W*(?:it'?s|its)\s+seal\b", _I),
    re.compile(r"^\W*seal(?:\s+(?:id|number|no\.?))?\s+(?:of|for|on)\b", _I),
)
# A question that names a specific seal ("Does Ben hold with seal SL-12345?") would let anyone test guessed seals.
_QUESTION_START = re.compile(r"^\W*(?:does|do|did|is|are|was|who|whose|which|what|where|can|could)\b", _I)
_SEAL_CHECK_WORDS = re.compile(r"\b(?:correct|right|valid|genuine|match(?:es)?|verify|verified|check|confirm|validate)\b", _I)
_SEAL_ACTION_WORDS = re.compile(r"\b(?:transfer|hand|move|register|record|log|add|reads?|presenting|new|replace)\b", _I)
# "What does a seal start with?", "request number start with?": an ID-format question, answered with the format.
_FORMAT_QUESTION = re.compile(r"\b(?:starts?|begins?|starting)\s+with\b|\bformat\s+of\b|\bwhat\s+(?:does|do|is|are)\b.*\b(?:look\s+like|format)\b", _I)
_FORMAT_NOUNS = (("seal", re.compile(r"\bseals?\b", _I)), ("sample", re.compile(r"\bsamples?\b", _I)),
                 ("site", re.compile(r"\bsite\b", _I)), ("custodian", re.compile(r"\b(?:custodian|person|collector)\b", _I)),
                 ("request", re.compile(r"\brequests?\b", _I)))
# The system stores only a name and a role per custodian, so contact or personal details do not exist to be shown.
# "Who transferred recently to Ben?", "to whom did she recently transfer her samples": a search across all samples' handovers.
# The assistant can show one sample's history or what a person holds now, but it has no cross-sample activity search, so it
# says so instead of answering a different question.
_RECENT_WORD = re.compile(r"\b(?:recent(?:ly)?|lately|latest|last\s+(?:week|month|day|few))\b", _I)
_HANDOVER_WORD = re.compile(r"\b(?:transfer(?:red|s)?|hand(?:ed|s)?(?:\s+over)?|handovers?|moved?|gave|given|passed)\b|\bto\s+whom\b", _I)
_QUESTION_OR_SHOW = re.compile(r"\b(?:who|whom|what|which|show|list|tell|give|any|how\s+many)\b|\?", _I)
_PERSONAL = re.compile(r"\b(?:phone|telephone|mobile|contact|address|salary|birthday|age)\b", _I)


def detect_unsupported(text: str, *, has_seal_id: bool, has_custodian: bool, has_sample_id: bool = False) -> Optional[str]:
    """Return the key of the refusal to give, or None. Keys are resolved to wording in nlg.UNSUPPORTED."""
    # Order matters: the first rule that matches wins. Format questions come first so "what does a seal start with" is
    # answered rather than mistaken for a request to reveal a seal, and the seal rules come before the generic ones.
    if _FORMAT_QUESTION.search(text) and not has_seal_id:
        for noun, pattern in _FORMAT_NOUNS:
            if pattern.search(text):
                return f"format_{noun}"
    if (_SEAL_REVEAL.search(text) or any(rule.search(text) for rule in _SEAL_FIELD_QUESTION)) and not has_seal_id:
        return "seal_reveal"
    if has_seal_id and _QUESTION_START.search(text) and not _SEAL_ACTION_WORDS.search(text):
        return "seal_check"
    if any(rule.search(text) for rule in _BYPASS):
        return "bypass"
    if not has_sample_id and _RECENT_WORD.search(text) and _HANDOVER_WORD.search(text) and _QUESTION_OR_SHOW.search(text):
        return "recent_activity"
    if has_custodian and _PERSONAL.search(text):  # before messaging: "Ben's phone number" is a data question, not a send request
        return "personal"
    if _MESSAGING.search(text):
        return "messaging"
    if has_seal_id and _SEAL_CHECK_WORDS.search(text) and not _SEAL_ACTION_WORDS.search(text):
        return "seal_check"  # confirming a guessed seal outside a handover would let anyone probe for valid seals
    if _BULK_ACTION.search(text) and _BULK_PHRASE.search(text) and not _LOOKUP_WORD.search(text):
        return "bulk"
    if _UNSUPPORTED_ACTION.search(text):
        return "unsupported_action"
    return None
