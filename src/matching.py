"""Matching helpers for audit.py.

Adds four things to the plain substring check:
  1. word-boundary matching        ("5 days" no longer matches "15 days")
  2. number normalisation          ("five days" == "5 days", "500mg" == "500 mg")
  3. simple negation detection     ("no penicillin allergy" is NOT a hit)
  4. optional section-aware search (look for allergy facts only in the Allergies section)

Fact schema (extends data/demo_cases.json, all new keys are optional):
  required_groups   list of term lists; every group needs one matching term (unchanged)
  check_negation    default True; set False for facts that are themselves negative
                    (e.g. "No known drug allergies")
  negation_groups   which groups are negation-checked; default [0] (the main entity)
  section           override the summary section this fact is searched in
Terms may end with "*" to allow a suffix, e.g. "allerg*" matches allergy/allergies.
"""

from __future__ import annotations

import re
from typing import Any

# --------------------------------------------------------------------------
# 1 + 2. Normalisation
# --------------------------------------------------------------------------

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_UNITS_1_9 = {k: v for k, v in _ONES.items() if 1 <= v <= 9}

_TENS_RE = re.compile(
    r"\b(" + "|".join(_TENS) + r")(?:[ \t]+(" + "|".join(_UNITS_1_9) + r"))?\b"
)
_ONES_RE = re.compile(r"\b(" + "|".join(_ONES) + r")\b")
_DOSE_UNIT_RE = re.compile(r"(\d)(mg|mcg|ml|iu|units?|g)\b")


def normalise(text: str) -> str:
    """Lowercase, unify hyphens, turn number words into digits, split '500mg'.

    Newlines are kept on purpose: the negation check uses them as boundaries.
    """
    text = text.lower()
    text = re.sub(r"(?<=[a-z])[-\u2010-\u2013](?=[a-z])", " ", text)  # follow-up -> follow up
    text = _TENS_RE.sub(lambda m: str(_TENS[m.group(1)] + _UNITS_1_9.get(m.group(2), 0)), text)
    text = _ONES_RE.sub(lambda m: str(_ONES[m.group(1)]), text)
    text = _DOSE_UNIT_RE.sub(r"\1 \2", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _term_pattern(term: str) -> re.Pattern[str]:
    wildcard = term.endswith("*")
    tokens = normalise(term.rstrip("*")).split()
    body = r"\s+".join(re.escape(token) for token in tokens)
    # not glued to letters/digits, and not the tail of a longer number (15, 0.5, 5-7)
    left = r"(?<![a-z0-9])(?<!\d[.,\-])"
    right = "" if wildcard else r"(?![a-z0-9])(?![.,]\d)"
    return re.compile(left + body + right)


# --------------------------------------------------------------------------
# 3. Negation (a small NegEx-style rule)
# --------------------------------------------------------------------------

_NEG_BEFORE = re.compile(
    r"\b(?:no|not|never|without|denies|denied|denying|negative for|free of|"
    r"absence of|absent|ruled out|rule out|no evidence of|no history of|no known)\b"
)
_NEG_AFTER = re.compile(
    r"^(?:\s+(?:was|were|is|are|has been|have been|remains?))?\s+"
    r"(?:ruled out|excluded|negative|absent|not seen|not present|not found|"
    r"not detected|not confirmed)\b"
)
_BOUNDARY = re.compile(r"[.;\n]|\b(?:but|however|although|except)\b")
_WINDOW_WORDS = 6


def is_negated(norm_text: str, start: int, end: int) -> bool:
    left = norm_text[max(0, start - 100):start]
    pieces = _BOUNDARY.split(left)
    clause = pieces[-1] if pieces else left
    words = clause.split()[-_WINDOW_WORDS:]
    if _NEG_BEFORE.search(" ".join(words)):
        return True
    right = norm_text[end:end + 60]
    right = _BOUNDARY.split(right)[0]
    return bool(_NEG_AFTER.match(right))


# --------------------------------------------------------------------------
# 4. Section splitting for the seven sections the prompt asks for
# --------------------------------------------------------------------------

_SECTION_PATTERNS = {
    "diagnosis": r"(?:discharge[ \t]+)?diagnos[ie]s",
    "treatment": r"hospital[ \t]+(?:treatment|course)",
    "medication": r"discharge[ \t]+medications?",
    "allergies": r"allerg(?:y|ies)",
    "pending_tests": r"pending[ \t]+(?:tests?|results?)(?:[ \t]+results?)?",
    "follow_up": r"follow[ \t-]?up",
    "condition": r"discharge[ \t]+condition",
}
_HEADING_RES = {
    key: re.compile(r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?[ \t]*(?:\d+\.[ \t]*)?(" + pat + r")", re.I)
    for key, pat in _SECTION_PATTERNS.items()
}

CATEGORY_TO_SECTION = {
    "diagnosis": "diagnosis",
    "medication": "medication",
    "allergy": "allergies",
    "pending_test": "pending_tests",
    "follow_up": "follow_up",
    "discharge_condition": "condition",
}


def split_sections(summary: str) -> dict[str, str]:
    """Split a model summary into {section_key: body text} (heading text excluded).

    A line is a heading only if the name is followed by '**', '__', ':' or the end of
    the line, so "Follow up with the physician..." is not mistaken for a heading.
    """
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in summary.splitlines():
        heading_key = None
        rest = ""
        for key, regex in _HEADING_RES.items():
            m = regex.match(line)
            if not m:
                continue
            remainder = line[m.end():]
            stripped = remainder.strip()
            if stripped == "" or stripped[:1] == ":" or stripped[:2] in ("**", "__"):
                heading_key = key
                rest = re.sub(r"^[\s*_:]+", "", remainder)
                break
        if heading_key:
            current = heading_key
            sections.setdefault(current, [])
            if rest.strip():
                sections[current].append(rest.strip())
        elif current:
            sections[current].append(line)
    return {key: "\n".join(lines).strip() for key, lines in sections.items()}


# --------------------------------------------------------------------------
# Public API used by audit.py
# --------------------------------------------------------------------------

def _group_hit(norm_text: str, alternatives: list[str], check_negation: bool) -> bool:
    for term in alternatives:
        for match in _term_pattern(term).finditer(norm_text):
            if check_negation and is_negated(norm_text, match.start(), match.end()):
                continue
            return True
    return False


def fact_is_present(summary: str, fact: dict[str, Any], section_aware: bool = False) -> bool:
    text = summary
    if section_aware:
        sections = split_sections(summary)
        if len(sections) >= 2:  # summary really has headings; otherwise use whole text
            key = fact.get("section") or CATEGORY_TO_SECTION.get(fact["category"])
            if key is not None:
                text = sections.get(key, "")
    norm_text = normalise(text)
    negation_groups = set(fact.get("negation_groups", [0]))
    use_negation = fact.get("check_negation", True)
    return all(
        _group_hit(norm_text, alternatives, use_negation and index in negation_groups)
        for index, alternatives in enumerate(fact["required_groups"])
    )
