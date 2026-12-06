"""Identifier formats shared by the NLU (extraction) and the tool layer (validation).

Keeping one definition means the text the NLU extracts is exactly what the
tool layer will accept; the tool layer still re-validates because it is a
system boundary and must not trust its caller.
"""

import re

# Pattern bodies (unanchored) are used by the NLU to find IDs inside free text.
SAMPLE_ID_BODY = r"[A-Z]{2}-\d{4}-\d{4}"
SEAL_ID_BODY = r"SL-\d{5}"
SITE_CODE_BODY = r"[A-Z]{2}-\d{2}"
CUSTODIAN_ID_BODY = r"C-\d{3}"

# Anchored versions are used for strict validation of values entering the tools.
SAMPLE_ID_RE = re.compile(rf"^{SAMPLE_ID_BODY}$")
SEAL_ID_RE = re.compile(rf"^{SEAL_ID_BODY}$")
SITE_CODE_RE = re.compile(rf"^{SITE_CODE_BODY}$")
CUSTODIAN_ID_RE = re.compile(rf"^{CUSTODIAN_ID_BODY}$")


# The is_* checks accept ``object`` and test the type first because they guard the tool layer, whose callers
# (the dialogue manager, a test, or a future API) are not trusted to pass strings.
def is_sample_id(value: object) -> bool:
    return isinstance(value, str) and SAMPLE_ID_RE.match(value) is not None


def is_seal_id(value: object) -> bool:
    return isinstance(value, str) and SEAL_ID_RE.match(value) is not None


def is_site_code(value: object) -> bool:
    return isinstance(value, str) and SITE_CODE_RE.match(value) is not None


def is_custodian_id(value: object) -> bool:
    return isinstance(value, str) and CUSTODIAN_ID_RE.match(value) is not None
