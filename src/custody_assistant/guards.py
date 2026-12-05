"""Recognise requests the assistant deliberately cannot or will not fulfil, so each gets a specific, honest answer.

These are plain pattern rules, not a model: a refusal must be reliable and explainable. Each rule is narrow, so
ordinary custody requests ("give me the history of ...", "list all samples") are not caught.
"""

import re
from typing import Optional

_I = re.I

_SEAL_REVEAL = re.compile(r"\b(?:what|which|show|tell|give|reveal|display|see|read|print|list|share)\b.*\bseals?\b", _I)
_BYPASS = (
    re.compile(r"\b(?:force|override|bypass|circumvent|skip|ignore|disable)\b\W+(?:\w+\W+){0,4}?"
               r"(?:check\w*|rules?|approval|seal|custodian|verification|validation|order|stage)\b", _I),
    re.compile(r"\bforce[ds]?\b", _I),  # nothing in normal custody work needs forcing, so the word alone is enough
    re.compile(r"\bwithout\W+(?:\w+\W+){0,2}?(?:check\w*|approval|verif\w+|seal)\b", _I),
)
_MESSAGING = re.compile(r"\b(?:e-?mail\w*|sms|notif\w*|text\s+message)\b", _I)
_BULK_ACTION = re.compile(r"\b(?:transfer|move|hand|register|approve|reject)\b", _I)
_BULK_PHRASE = re.compile(
    r"\b(?:everything|all\s+(?:the\s+)?samples?|every\s+sample|(?:\d+|several|multiple|many|bulk)\s+(?:of\s+the\s+)?samples?"
    r"|at\s+once|in\s+bulk)\b", _I)
_LOOKUP_WORD = re.compile(r"\b(?:list|show|which|what|who)\b", _I)
_UNSUPPORTED_ACTION = re.compile(
    r"^\W*(?:(?:please|kindly)\s+|(?:can|could|would|will)\s+you\s+)*"
    r"(?:print|export|download|upload|import|back\s?up|dump|generate|mark|rename|copy)\b", _I)
_SEAL_CHECK_WORDS = re.compile(r"\b(?:correct|right|valid|genuine|match(?:es)?|verify|verified|check|confirm|validate)\b", _I)
_SEAL_ACTION_WORDS = re.compile(r"\b(?:transfer|hand|move|register|record|log|add|reads?|presenting|new|replace)\b", _I)
_PERSONAL = re.compile(r"\b(?:phone|telephone|mobile|contact|address|salary|birthday|age)\b", _I)


def detect_unsupported(text: str, *, has_seal_id: bool, has_custodian: bool) -> Optional[str]:
    """Return the key of the refusal to give, or None. Keys are resolved to wording in nlg.UNSUPPORTED."""
    if _SEAL_REVEAL.search(text) and not has_seal_id:
        return "seal_reveal"
    if any(rule.search(text) for rule in _BYPASS):
        return "bypass"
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
