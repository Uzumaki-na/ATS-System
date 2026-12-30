"""Phase 3 evidence extraction and linking.

Pure, deterministic helpers that attach source-anchored, contact-redacted
evidence to structured job requirements and candidate results without altering
TriadRank's Phase 1/2 scoring formulas, weights, or ordering.

All returned offsets are Unicode code-point indices into the exact text field
accompanying them (``source_text`` for JD requirements, ``snippet`` for each
localized excerpt), so frontends can slice safely with code-point indexing.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from pipeline.scoring import Breakdown, keywords as extract_keywords

Priority = Literal["required", "preferred", "unspecified"]
PriorityBasis = Literal["section_header", "inline_cue", "none"]
EvidenceStatus = Literal["demonstrated", "mentioned", "negated", "unknown"]
MatchType = Literal["exact", "alias", "none"]
ContextKind = Literal["demonstrated", "mentioned", "negated"]

MAX_JD_SOURCE_CHARS = 20_000
MAX_EXCERPTS_PER_REQ = 3
MAX_ALIASES_PER_REQ = 12
MAX_SNIPPET_CHARS = 280
MAX_KEYWORD_SAMPLE = 15

# Contact redaction patterns (preserve newlines, Unicode, and spaced year ranges).
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b(?:linkedin|github)\.com/\S+)",
    re.IGNORECASE,
)
_YEAR_RANGE_RE = r"\b(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}\b"
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?|\d{2,4}[\s.\-])\d{3,4}[\s.\-]\d{3,4}(?!\d)"
)
_PHONE_OR_YEAR_RE = re.compile(f"({_YEAR_RANGE_RE})|({_PHONE_RE.pattern})")

# Section headers (line-level) for JD priority tracking.
_HEADER_LINE_RE = re.compile(r"^\s*(?:[#*_\-•]+\s*)?([A-Za-z][A-Za-z0-9 /&'’\-]{1,60}?)\s*:?\s*$")
_REQUIRED_HEADER_RE = re.compile(
    r"\b(?:requirements?|required|must[\s\-]haves?|minimum\s+qualifications?|"
    r"basic\s+qualifications?|essential(?:\s+skills|\s+qualifications)?|"
    r"what\s+you(?:'|’)ll\s+need|what\s+we(?:'|’)re\s+looking\s+for|"
    r"required\s+qualifications?|core\s+qualifications?)\b",
    re.IGNORECASE,
)
_REQUIRED_HEADER_FULL_RE = re.compile(
    r"^(?:key\s+|core\s+|minimum\s+|basic\s+|essential\s+|mandatory\s+|job\s+|role\s+)?"
    r"(?:requirements?|required|must[\s\-]haves?|qualifications?|essential|mandatory|"
    r"what\s+you(?:'|’)ll\s+need|what\s+we(?:'|’)re\s+looking\s+for)"
    r"(?:\s+(?:skills?|qualifications?|requirements?|experience|criteria|background))?$",
    re.IGNORECASE,
)
_PREFERRED_HEADER_RE = re.compile(
    r"\b(?:nice[\s\-]to[\s\-]haves?|preferred|bonus|plus(?:es)?|desired|"
    r"good[\s\-]to[\s\-]haves?|optional|additional\s+qualifications?|"
    r"preferred\s+qualifications?|would\s+be\s+a\s+plus)\b",
    re.IGNORECASE,
)
_PREFERRED_HEADER_FULL_RE = re.compile(
    r"^(?:nice[\s\-]to[\s\-]haves?|good[\s\-]to[\s\-]haves?|preferred|bonus|plus(?:es)?|"
    r"desired|desirable|optional|additional|would\s+be\s+a\s+plus)"
    r"(?:\s+(?:skills?|qualifications?|requirements?|experience|criteria|points?))?$",
    re.IGNORECASE,
)
_NEUTRAL_HEADER_RE = re.compile(
    r"\b(?:responsibilities|duties|about(?:\s+us|\s+the\s+role)?|overview|"
    r"summary|benefits|what\s+we\s+offer|compensation|education|"
    r"role\s+description|job\s+description|who\s+we\s+are)\b",
    re.IGNORECASE,
)
_NEUTRAL_HEADER_FULL_RE = re.compile(
    r"^(?:responsibilities|duties|about(?:\s+us|\s+the\s+role)?|overview|"
    r"summary|benefits|what\s+we\s+offer|compensation|education|"
    r"role\s+description|job\s+description|who\s+we\s+are|skills?|technical\s+skills?)$",
    re.IGNORECASE,
)

# Negated priority cues (must prevent false "required"/"preferred" matches).
_NEGATED_REQUIRED_RE = re.compile(
    r"\b(?:not|never|no\s+longer)\s+(?:strictly\s+|necessarily\s+|always\s+|really\s+|formally\s+)?"
    r"(?:required|mandatory|essential|necessary|needed|a\s+must(?:[\s\-]have)?|a\s+requirement)\b|"
    r"\b(?:is|are|was|were)(?:n't|n’t)\s+(?:strictly\s+|necessarily\s+)?"
    r"(?:required|mandatory|essential|necessary|needed|a\s+must(?:[\s\-]have)?|a\s+requirement)\b",
    re.IGNORECASE,
)
_NEGATED_PREFERRED_RE = re.compile(
    r"\b(?:not|no\s+longer)\s+(?:preferred|optional|a\s+plus|bonus|desirable)\b|"
    r"\b(?:is|are|was|were)(?:n't|n’t)\s+(?:preferred|optional|a\s+plus|bonus|desirable)\b",
    re.IGNORECASE,
)

# Inline priority cues (clause/span level).
_INLINE_PREFERRED_RE = re.compile(
    r"\b(?:nice[\s\-]to[\s\-]haves?|good[\s\-]to[\s\-]haves?|preferred|bonus|plus(?:es)?\s*:|"
    r"a\s+plus|optional|ideally|familiarity\s+with|exposure\s+to|desirable|desired)\b",
    re.IGNORECASE,
)
_INLINE_REQUIRED_RE = re.compile(
    r"\b(?:required|requirements?\s*:|must[\s\-]haves?|must\s+be|must\s+know|mandatory|essential|"
    r"minimum\s+of|at\s+least)\b",
    re.IGNORECASE,
)
_PREFIX_LABEL_RE = re.compile(
    r"^\s*(?:[,;\-•▪◦‣*]\s*)*(?:requirements?|required|must[\s\-]haves?|mandatory|essential|"
    r"nice[\s\-]to[\s\-]haves?|good[\s\-]to[\s\-]haves?|preferred|bonus|plus(?:es)?|optional|desired)\s*:",
    re.IGNORECASE,
)
_BARE_CUE_CLAUSE_RE = re.compile(
    r"^\s*(?:(?:is|are|would\s+be|still|also|only|just)\s+)*"
    r"(?:nice[\s\-]to[\s\-]haves?|good[\s\-]to[\s\-]haves?|preferred|bonus|a\s+plus|optional|desirable|desired|"
    r"required|mandatory|essential|not\s+(?:strictly\s+)?(?:required|mandatory|essential|necessary|needed))"
    r"\s*[.!]?\s*$",
    re.IGNORECASE,
)

# Negation cues checked in the immediate left clause before a skill mention.
_NEGATION_RE = re.compile(
    r"\b(?:no\s+(?:prior\s+|production\s+|hands[\s\-]on\s+|direct\s+)?experience(?:\s+(?:with|in|using|of))?|"
    r"lack(?:s|ed|ing)?\s+(?:experience|knowledge|skills?|proficiency)(?:\s+(?:with|in|of))?|"
    r"without\s+(?:any\s+)?(?:experience|knowledge|background)(?:\s+(?:with|in|of))?|"
    r"not\s+(?:familiar|experienced|proficient|versed|comfortable)(?:\s+(?:with|in))?|"
    r"unfamiliar\s+with|"
    r"no\s+(?:background|exposure|knowledge|hands[\s\-]on|proficiency)(?:\s+(?:with|in|of))?|"
    r"never\s+(?:used|worked\s+with|deployed)|"
    r"(?:have|has|had)(?:n't|n’t|\s+not)\s+(?:used|worked\s+with|deployed)|"
    r"(?:did)(?:n't|n’t|\s+not)\s+(?:use|work\s+with|deploy)|"
    r"(?:little|limited)\s+to\s+no\s+(?:experience|exposure|knowledge)(?:\s+(?:with|in|of))?|"
    r"don(?:'|’)t\s+have\s+(?:any\s+)?(?:experience|knowledge)(?:\s+(?:with|in|of))?|"
    r"do\s+not\s+have\s+(?:any\s+)?(?:experience|knowledge)(?:\s+(?:with|in|of))?|"
    r"zero\s+experience(?:\s+(?:with|in|of))?|"
    r"not\s+worked\s+with|"
    r"excluding|except\s+for)\b",
    re.IGNORECASE,
)
_NEGATION_WITHIN_CLAUSE_NEGATED_LIST_RE = re.compile(
    r"\b(?:no|lack(?:s|ed|ing)?|without|never\s+(?:used|worked\s+with)|"
    r"not\s+(?:familiar|proficient|experienced)\s+(?:with|in))\b",
    re.IGNORECASE,
)
# Postposed negation anchored immediately after a skill span within the same clause.
_POSTPOSED_NEGATION_RE = re.compile(
    r"^\s*(?:(?:experience|skills?|knowledge|proficiency|exposure|background)\s*)?"
    r"(?:"
    r"[:\-–—]\s*(?:"
    r"no(?:\s+(?:prior|production|hands[\s\-]on|direct))?\s+"
    r"(?:experience|knowledge|exposure|background|proficiency|skills?)\b|"
    r"none\b|n/?a\b|nil\b|zero(?:\s+experience)?\b|0(?:\.0+)?\s*(?:years?|yrs?)\b|"
    r"never\s+used\b|not\s+(?:used|experienced|familiar|proficient|applicable)\b|"
    r"no(?=\s*(?:[.,;!?)\]]|$))"
    r")|"
    r"[\(\[]\s*(?:"
    r"no(?:\s+(?:prior|production|hands[\s\-]on|direct))?\s+"
    r"(?:experience|knowledge|exposure|background|proficiency|skills?)|"
    r"none|n/?a|nil|zero(?:\s+experience)?|0(?:\.0+)?\s*(?:years?|yrs?)|"
    r"never\s+used|not\s+(?:used|applicable)"
    r")\s*[\)\]]|"
    r"(?:is|are|was|were)\s+(?:not\s+(?:used|applicable|experienced|familiar|proficient)|"
    r"never\s+used|none|unavailable|lacking)\b|"
    r"(?:not\s+used|never\s+used|no\s+experience|0(?:\.0+)?\s*(?:years?|yrs?)\s*(?:of\s+)?experience)\b"
    r")",
    re.IGNORECASE,
)
# Immediate right-hand positive quantifier/marker (stops left-hand list negation spillover).
_RIGHT_POSITIVE_OVERRIDE_RE = re.compile(
    r"^\s*[:\-–—]\s*(?:[1-9]\d*(?:\.\d+)?\+?\s*(?:years?|yrs?)|yes|proficient|expert|strong|advanced|intermediate)\b",
    re.IGNORECASE,
)

# Demonstrated-experience cues in the same clause.
_DEMONSTRATED_RE = re.compile(
    r"\b(?:built|designed|developed|deployed|implemented|architected|engineered|"
    r"maintained|led|managed|migrated|optimized|automated|shipped|created|"
    r"administered|configured|integrated|delivered|authored|operated|scaled|"
    r"production|years?\s+(?:of\s+)?(?:experience\s+)?(?:in|with|using)|"
    r"worked\s+(?:on|with)|experienced\s+(?:in|with)|proficient\s+(?:in|with)|"
    r"strong\s+(?:experience|background|proficiency)\s+(?:in|with))\b",
    re.IGNORECASE,
)
_SKILL_LIST_HEADER_RE = re.compile(
    r"^\s*(?:[-•▪◦‣*]\s*)?(?:technical\s+)?(?:skills?|technologies|tech\s+stack|core\s+competencies|tools|languages|frameworks|keywords)\s*[:\-–—]",
    re.IGNORECASE,
)
# Inline skill-list header detector (allows splitting flattened PDF text mid-line).
_INLINE_SKILL_LIST_START_RE = re.compile(
    r"(?<!^)(?<=\s)(?:"
    r"(?i:(?:technical\s+)?(?:skills?|technologies|tech\s+stack|core\s+competencies|keywords)\s*[:\-–—])"
    r"|(?:Tools|Languages|Frameworks)\s*[:\-–—]"
    r")",
)
_NON_BREAKING_DOT_PREFIX_RE = re.compile(
    r"(?:\b(?:Ph|Dr|Mr|Mrs|Ms|Jr|Sr|vs|etc|e\.g|i\.e|B\.S|M\.S|B\.A|M\.A|A\.S|A\.A|B\.Eng|M\.Eng)|"
    r"\b[A-Z]|\d)$",
    re.IGNORECASE,
)

# JD years & education requirement patterns.
_JD_YEARS_RE = re.compile(
    r"(?<![\d.])(\d{1,2}(?:\.\d+)?)\s*(?:\+|to|\-|–|—)?\s*(?:\d{1,2}(?:\.\d+)?\s*\+?)?\s*(?:years?|yrs?)\b"
    r"(?:\s+(?:of\s+)?(?:professional\s+|relevant\s+|industry\s+|software\s+|hands[\s\-]on\s+)?experience)?",
    re.IGNORECASE,
)
_JD_YEARS_RANGE_RE = re.compile(
    r"(?<![\d.])(\d{1,2}(?:\.\d+)?)\s*(?:\-|–|—|to)\s*(\d{1,2}(?:\.\d+)?)\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_RESUME_DURATION_RE = re.compile(
    r"(?<![\d.])(\d{1,2}(?:\.\d+)?)\+?\s*(?:years?|yrs?)\b(?:\s+(?:of\s+)?(?:experience|in|with))?|"
    r"\b(?:19|20)\d{2}\s*(?:[-–—]|\bto\b)\s*(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?"
    r"(?:(?:19|20)\d{2}|present|current|now)\b",
    re.IGNORECASE,
)

_DEGREE_SPECS: List[Tuple[str, str, re.Pattern[str]]] = [
    ("phd", "PhD / Doctorate", re.compile(r"\b(ph\.?d\.?|doctorate|doctoral)\b", re.IGNORECASE)),
    ("master", "Master's degree", re.compile(r"\b(m\.?s\.?|m\.?a\.?|m\.?eng\.?|mba|master(?:'s|s)?)\b", re.IGNORECASE)),
    ("bachelor", "Bachelor's degree", re.compile(r"\b(b\.?s\.?|b\.?a\.?|b\.?eng\.?|bachelor(?:'s|s)?|undergraduate)\b", re.IGNORECASE)),
    ("associate", "Associate degree", re.compile(r"\b(a\.s\.?|a\.?a\.?|associate(?:'s|s)?)\b", re.IGNORECASE)),
]


def _normalize_newlines(text: str) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n")


def redact_contacts(text: str) -> Tuple[str, bool]:
    """Redact emails, URLs, and phone numbers while keeping year ranges & Unicode intact."""
    if not text:
        return "", False
    normalized = _normalize_newlines(text)
    redacted = False

    def _sub_email(match: re.Match[str]) -> str:
        nonlocal redacted
        redacted = True
        return "[email redacted]"

    def _sub_url(match: re.Match[str]) -> str:
        nonlocal redacted
        redacted = True
        return "[link redacted]"

    def _sub_phone_or_year(match: re.Match[str]) -> str:
        nonlocal redacted
        if match.group(1) is not None:
            return match.group(1)
        redacted = True
        return "[phone redacted]"

    out = _EMAIL_RE.sub(_sub_email, normalized)
    out = _URL_RE.sub(_sub_url, out)
    out = _PHONE_OR_YEAR_RE.sub(_sub_phone_or_year, out)
    return out, redacted


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return cleaned or "item"


def _line_spans(text: str) -> List[Tuple[int, int, str]]:
    """Return (start, end, line_text) with exact code-point offsets."""
    spans: List[Tuple[int, int, str]] = []
    pos = 0
    for raw_line in text.split("\n"):
        start = pos
        end = pos + len(raw_line)
        spans.append((start, end, raw_line))
        pos = end + 1
    return spans


def _find_line_for_offset(line_spans: Sequence[Tuple[int, int, str]], offset: int) -> Tuple[int, int, int, str]:
    for idx, (s, e, line) in enumerate(line_spans):
        if s <= offset <= e:
            return idx, s, e, line
    if line_spans:
        last_idx = len(line_spans) - 1
        s, e, line = line_spans[last_idx]
        return last_idx, s, e, line
    return 0, 0, 0, ""


def _make_snippet(
    text: str,
    match_start: int,
    match_end: int,
    max_chars: int = MAX_SNIPPET_CHARS,
) -> Tuple[str, int, int]:
    """Build a readable, localized snippet containing [match_start:match_end].

    Returns ``(snippet, snippet_start, snippet_end)`` where
    ``snippet[snippet_start:snippet_end] == text[match_start:match_end]``.
    """
    n = len(text)
    match_start = max(0, min(match_start, n))
    match_end = max(match_start, min(match_end, n))
    match_len = match_end - match_start

    # Prefer the containing line when it fits comfortably.
    line_start = text.rfind("\n", 0, match_start)
    line_start = 0 if line_start == -1 else line_start + 1
    line_end = text.find("\n", match_end)
    line_end = n if line_end == -1 else line_end

    if (line_end - line_start) <= max_chars:
        win_start, win_end = line_start, line_end
    else:
        pad = max(24, (max_chars - match_len) // 2)
        win_start = max(line_start, match_start - pad)
        win_end = min(line_end, match_end + pad)
        # Snap outward/inward to avoid cutting words mid-token when possible.
        if win_start > line_start:
            sp = text.find(" ", win_start, match_start)
            if sp != -1 and sp + 1 <= match_start:
                win_start = sp + 1
        if win_end < line_end:
            sp = text.rfind(" ", match_end, win_end)
            if sp != -1 and sp >= match_end:
                win_end = sp

    # Strip outer spaces without breaking offsets relative to match.
    while win_start < match_start and text[win_start].isspace():
        win_start += 1
    while win_end > match_end and text[win_end - 1].isspace():
        win_end -= 1

    snippet = text[win_start:win_end]
    return snippet, match_start - win_start, match_end - win_start


def _split_clauses(line: str, *, split_inline_headers: bool = False, split_while: bool = False) -> List[Tuple[int, int]]:
    """Split a line into local clause (start, end) offsets without breaking abbreviations or tech names."""
    n = len(line)
    if n == 0:
        return [(0, 0)]

    cuts: set[int] = set()
    # Hard delimiter characters (; | • ▪ ◦ ‣ ● ■) and sentence-ending . ! ?
    for i, ch in enumerate(line):
        if ch in ";|•▪◦‣●■":
            cuts.add(i + 1)
        elif ch in "!?":
            if i + 1 == n or line[i + 1].isspace():
                cuts.add(i + 1)
        elif ch == ".":
            next_is_end_or_space = (i + 1 == n) or line[i + 1].isspace()
            if not next_is_end_or_space:
                continue
            prefix = line[max(0, i - 10):i]
            if _NON_BREAKING_DOT_PREFIX_RE.search(prefix):
                continue
            cuts.add(i + 1)

    # Contrastive conjunction boundaries.
    contrast_pattern = r"\b(?:but|however|although|whereas|yet)\b"
    for m in re.finditer(contrast_pattern, line, re.IGNORECASE):
        cuts.add(m.start())
    if split_while:
        for m in re.finditer(r",\s+while\b", line, re.IGNORECASE):
            cuts.add(m.start())

    # Inline skill-list headers (e.g., flattened PDF "Built Python app Skills: SQL").
    if split_inline_headers:
        for m in _INLINE_SKILL_LIST_START_RE.finditer(line):
            cuts.add(m.start())

    boundaries = [0, *sorted(c for c in cuts if 0 < c < n), n]
    clauses: List[Tuple[int, int]] = []
    for s, e in zip(boundaries, boundaries[1:]):
        if s < e:
            clauses.append((s, e))
    return clauses or [(0, n)]


def _mask_spans(text: str, pattern: re.Pattern[str]) -> str:
    """Replace matched spans with spaces to preserve string length while hiding them from later regexes."""
    return pattern.sub(lambda m: " " * (m.end() - m.start()), text)


def _extract_clause_cue(clause_text: str) -> Tuple[Optional[Priority], bool, bool]:
    """Return (priority, has_negated_required, is_prefix_label) for a clause."""
    has_neg_req = bool(_NEGATED_REQUIRED_RE.search(clause_text))
    masked = _mask_spans(clause_text, _NEGATED_REQUIRED_RE)
    masked = _mask_spans(masked, _NEGATED_PREFERRED_RE)
    is_prefix = bool(_PREFIX_LABEL_RE.match(clause_text))

    pref_m = _INLINE_PREFERRED_RE.search(masked)
    req_m = _INLINE_REQUIRED_RE.search(masked)
    if pref_m and req_m:
        # If both survive in the same unsplit chunk, prefer the closer/first explicit prefix or preferred cue.
        prio: Priority = "preferred" if pref_m.start() < req_m.start() else "required"
        return prio, has_neg_req, is_prefix
    if pref_m:
        return "preferred", has_neg_req, is_prefix
    if req_m:
        return "required", has_neg_req, is_prefix
    return None, has_neg_req, is_prefix


def _count_cues(clause_text: str) -> int:
    """Count distinct priority or negated-priority cue occurrences in a clause."""
    spans: List[Tuple[int, int]] = []
    for pat in (_NEGATED_REQUIRED_RE, _NEGATED_PREFERRED_RE):
        spans.extend((m.start(), m.end()) for m in pat.finditer(clause_text))
    masked = _mask_spans(clause_text, _NEGATED_REQUIRED_RE)
    masked = _mask_spans(masked, _NEGATED_PREFERRED_RE)
    for pat in (_INLINE_PREFERRED_RE, _INLINE_REQUIRED_RE):
        spans.extend((m.start(), m.end()) for m in pat.finditer(masked))
    return len(spans)


def _classify_header_priority(line: str) -> Optional[Priority]:
    """Return a new section priority if ``line`` looks like a standalone section header."""
    stripped = line.strip()
    if not stripped or len(stripped) > 64:
        return None
    # Inline labeled clauses ("Required: Python; preferred: SQL" or "Required: Python")
    # must NOT establish section priority for subsequent lines.
    if ";" in stripped or "|" in stripped:
        return None
    if ":" in stripped and not stripped.endswith(":"):
        return None
    has_heading_marker = stripped.endswith(":") or stripped.startswith("#")
    if not has_heading_marker:
        if stripped.endswith(".") or "," in stripped or stripped.startswith(("-", "•", "*")):
            return None
        if len(stripped.split()) > 5:
            return None
    match = _HEADER_LINE_RE.match(stripped)
    candidate = (match.group(1) if match else stripped).strip()
    if has_heading_marker:
        if _PREFERRED_HEADER_RE.search(candidate):
            return "preferred"
        if _REQUIRED_HEADER_RE.search(candidate):
            return "required"
        if _NEUTRAL_HEADER_RE.search(candidate):
            return "unspecified"
    else:
        if _PREFERRED_HEADER_FULL_RE.match(candidate):
            return "preferred"
        if _REQUIRED_HEADER_FULL_RE.match(candidate):
            return "required"
        if _NEUTRAL_HEADER_FULL_RE.match(candidate):
            return "unspecified"
    return None


def _build_jd_priority_spans(line: str, section_priority: Priority) -> List[Tuple[int, int, Priority, PriorityBasis]]:
    """Resolve (start, end, priority, basis) spans across a JD line at clause/sub-clause precision."""
    hard_clauses = _split_clauses(line, split_while=True)
    # Build per-hard-clause resolution, handling bare contrastive predicates
    # like "Python is not required, but preferred".
    entries: List[Tuple[int, int, Optional[Priority], bool, bool]] = []
    for cs, ce in hard_clauses:
        seg = line[cs:ce]
        prio, neg_req, is_prefix = _extract_clause_cue(seg)
        entries.append((cs, ce, prio, neg_req, is_prefix))

    # Attach bare trailing predicate cues ("but preferred", "though optional") to preceding clause.
    for i in range(1, len(entries)):
        cs, ce, prio, neg_req, _ = entries[i]
        seg_no_conj = re.sub(r"^\s*(?:,\s*)?(?:but|however|although|whereas|yet|while)\b", "", line[cs:ce], flags=re.IGNORECASE)
        if _BARE_CUE_CLAUSE_RE.match(seg_no_conj) and (prio is not None or neg_req):
            ps, pe, _, _, pis = entries[i - 1]
            entries[i - 1] = (ps, pe, prio, neg_req, pis)

    spans: List[Tuple[int, int, Priority, PriorityBasis]] = []
    for cs, ce, hard_prio, hard_neg_req, hard_is_prefix in entries:
        seg = line[cs:ce]
        if _count_cues(seg) >= 2:
            # Split multi-cue hard clause on commas and and/or coordinators so
            # "Python required, SQL preferred" and "Python is required and SQL is preferred"
            # each resolve locally while coordinated lists with a single cue stay grouped.
            split_positions = [m.start() for m in re.finditer(r",|\b(?:and|or)\b", seg, re.IGNORECASE)]
            pts = [0, *split_positions, len(seg)]
            raw_parts: List[Tuple[int, int, Optional[Priority], bool, bool]] = []
            for ps, pe in zip(pts, pts[1:]):
                p_text = seg[ps:pe]
                prio, neg_req, is_prefix = _extract_clause_cue(p_text)
                raw_parts.append((cs + ps, cs + pe, prio, neg_req, is_prefix))

            # Only use sub-clause splitting when at least 2 distinct parts carry cues.
            cued_indices = [idx for idx, (_, _, pr, nr, _) in enumerate(raw_parts) if pr is not None or nr]
            if len(cued_indices) >= 2:
                # Forward-propagate prefix labels ("Required: Python, SQL, Preferred: Go")
                resolved: List[Optional[Tuple[Priority, PriorityBasis]]] = [None] * len(raw_parts)
                active_prefix: Optional[Priority] = None
                for idx, (_, _, pr, nr, is_prefix) in enumerate(raw_parts):
                    if pr is not None:
                        resolved[idx] = (pr, "inline_cue")
                        active_prefix = pr if is_prefix else None
                    elif nr:
                        resolved[idx] = ("unspecified", "none")
                        active_prefix = None
                    elif active_prefix is not None:
                        resolved[idx] = (active_prefix, "inline_cue")

                # Backward-propagate trailing non-prefix cues for un-cued items
                # ("Python required, SQL and Docker preferred").
                next_trailing: Optional[Priority] = None
                for idx in range(len(raw_parts) - 1, -1, -1):
                    _, _, pr, nr, is_prefix = raw_parts[idx]
                    if resolved[idx] is not None:
                        next_trailing = pr if (pr is not None and not is_prefix) else None
                    elif next_trailing is not None:
                        resolved[idx] = (next_trailing, "inline_cue")

                for idx, (ss, se, _, _, _) in enumerate(raw_parts):
                    if resolved[idx] is not None:
                        spans.append((ss, se, resolved[idx][0], resolved[idx][1]))
                    elif section_priority != "unspecified":
                        spans.append((ss, se, section_priority, "section_header"))
                    else:
                        spans.append((ss, se, "unspecified", "none"))
                continue

        # Single-cue or uncued hard clause (preserves coordinated lists!).
        if hard_prio is not None:
            spans.append((cs, ce, hard_prio, "inline_cue"))
        elif hard_neg_req:
            # Explicit "not required" overrides section header inheritance.
            spans.append((cs, ce, "unspecified", "none"))
        elif section_priority != "unspecified":
            spans.append((cs, ce, section_priority, "section_header"))
        else:
            spans.append((cs, ce, "unspecified", "none"))

    return spans


def _priority_at_offset(
    line_spans: Sequence[Tuple[int, int, str]],
    line_priority_spans: Sequence[Sequence[Tuple[int, int, Priority, PriorityBasis]]],
    offset: int,
) -> Tuple[Priority, PriorityBasis]:
    line_idx, line_start, _, _ = _find_line_for_offset(line_spans, offset)
    if line_idx >= len(line_priority_spans):
        return "unspecified", "none"
    rel = offset - line_start
    for s, e, prio, basis in line_priority_spans[line_idx]:
        if s <= rel < e or (s <= rel <= e and e == s):
            return prio, basis
    last = line_priority_spans[line_idx][-1] if line_priority_spans[line_idx] else None
    return (last[2], last[3]) if last is not None else ("unspecified", "none")


_PRIORITY_RANK: Dict[Priority, int] = {"required": 3, "preferred": 2, "unspecified": 1}


def _skill_boundary_pattern(term: str) -> re.Pattern[str]:
    """Build a regex matching ``term`` while preserving technical tokens like C++, C#, .NET, Node.js."""
    escaped = re.escape(term)
    left = r"(?<![A-Za-z0-9_.])" if term.startswith(".") else r"(?<![A-Za-z0-9_])"
    if term[-1] in "+#":
        right = r"(?![A-Za-z0-9_])"
    elif term.casefold() in {"c", "f", "j"}:
        right = r"(?![A-Za-z0-9_+#])"
    else:
        right = r"(?![A-Za-z0-9_])"
    return re.compile(rf"{left}{escaped}{right}", re.IGNORECASE)


def _find_fallback_skill_spans(text: str, skills: Sequence[str]) -> List[Dict[str, Any]]:
    """Word-boundary fallback if an extractor lacks ``extract_skill_spans``."""
    raw: List[Dict[str, Any]] = []
    for skill in skills:
        clean = skill.strip()
        if not clean:
            continue
        pattern = _skill_boundary_pattern(clean)
        for m in pattern.finditer(text):
            raw.append({
                "skill": clean,
                "category": "other",
                "match": m.group(0),
                "alias": m.group(0).casefold(),
                "start": m.start(),
                "end": m.end(),
            })
    raw.sort(key=lambda item: (item["start"], -(item["end"] - item["start"])))
    # Keep longest non-overlapping match at each position.
    spans: List[Dict[str, Any]] = []
    last_end = -1
    for item in raw:
        if item["start"] < last_end:
            continue
        spans.append(item)
        last_end = item["end"]
    return spans


def _safe_extract_spans(extractor: Any, text: str, fallback_skills: Sequence[str] = ()) -> List[Dict[str, Any]]:
    if extractor is not None and callable(getattr(extractor, "extract_skill_spans", None)):
        spans = extractor.extract_skill_spans(text) or []
        if spans or not fallback_skills:
            return spans
    return _find_fallback_skill_spans(text, fallback_skills)


def _safe_get_aliases(extractor: Any, skill: str) -> List[str]:
    if extractor is not None and callable(getattr(extractor, "get_skill_aliases", None)):
        return list(extractor.get_skill_aliases(skill) or [])
    return []


def build_jd_evidence(
    job_description: str,
    job_skills: Iterable[str],
    extractor: Any = None,
    scoring_mode: Optional[str] = "weighted",
    max_chars: int = MAX_JD_SOURCE_CHARS,
) -> Dict[str, Any]:
    """Build structured, source-anchored JD requirements without inventing items."""
    sanitized, redacted = redact_contacts(job_description)
    truncated = len(sanitized) > max_chars
    source_text = sanitized[:max_chars] if truncated else sanitized

    line_spans = _line_spans(source_text)
    line_priority_spans: List[List[Tuple[int, int, Priority, PriorityBasis]]] = []
    current_section: Priority = "unspecified"
    for _, _, line in line_spans:
        new_header = _classify_header_priority(line)
        if new_header is not None:
            current_section = new_header
            basis: PriorityBasis = "section_header" if current_section != "unspecified" else "none"
            line_priority_spans.append([(0, len(line), current_section, basis)])
        else:
            line_priority_spans.append(_build_jd_priority_spans(line, current_section))

    # Build canonical skill map from the exact list used by JobFeatures.
    canonical_skills: Dict[str, str] = {}
    for s in job_skills or []:
        clean = str(s).strip()
        if clean:
            canonical_skills.setdefault(clean.casefold(), clean)

    # Locate skill spans in source_text using the same extractor.
    raw_spans = _safe_extract_spans(extractor, source_text, list(canonical_skills.values()))
    spans_by_skill: Dict[str, List[Dict[str, Any]]] = {}
    for span in raw_spans:
        key = str(span.get("skill", "")).strip().casefold()
        if key in canonical_skills:
            spans_by_skill.setdefault(key, []).append(span)

    # Ensure every JD skill in canonical_skills gets a fallback regex span if missed (e.g. beyond truncation or custom test stub).
    for key, canon in canonical_skills.items():
        if key not in spans_by_skill:
            extra = _find_fallback_skill_spans(source_text, [canon])
            if extra:
                spans_by_skill[key] = extra

    if scoring_mode == "coverage":
        skill_signals = ["skill_coverage"]
        skills_scored = True
    elif scoring_mode == "weighted":
        skill_signals = ["skill_overlap"]
        skills_scored = True
    else:
        skill_signals = []
        skills_scored = False

    requirements: List[Dict[str, Any]] = []
    used_ids: Dict[str, int] = {}

    def _unique_id(base: str) -> str:
        count = used_ids.get(base, 0)
        used_ids[base] = count + 1
        return base if count == 0 else f"{base}_{count + 1}"

    # 1. Skill requirements (ordered by first appearance, preserving exact Phase 1 skill set).
    skill_entries: List[Tuple[int, Dict[str, Any]]] = []
    for key, canon in canonical_skills.items():
        occurrences_raw = spans_by_skill.get(key, [])
        occurrences: List[Dict[str, Any]] = []
        best_occ: Optional[Dict[str, Any]] = None
        matched_forms: List[str] = []

        for occ in occurrences_raw:
            start = int(occ["start"])
            end = int(occ["end"])
            exact_text = source_text[start:end]
            prio, basis = _priority_at_offset(line_spans, line_priority_spans, start)
            snippet, s_start, s_end = _make_snippet(source_text, start, end)
            entry = {
                "start": start,
                "end": end,
                "exact_text": exact_text,
                "snippet": snippet,
                "snippet_start": s_start,
                "snippet_end": s_end,
                "priority": prio,
                "priority_basis": basis,
            }
            occurrences.append(entry)
            if exact_text.casefold() != key and exact_text not in matched_forms:
                matched_forms.append(exact_text)
            if best_occ is None or _PRIORITY_RANK[prio] > _PRIORITY_RANK[best_occ["priority"]]:
                best_occ = entry

        # Known aliases from SkillTrie (real aliases only, never invented).
        known_aliases = _safe_get_aliases(extractor, canon)
        alias_list: List[str] = []
        for candidate_alias in [*matched_forms, *known_aliases]:
            cleaned_alias = str(candidate_alias).strip()
            if (
                cleaned_alias
                and cleaned_alias.casefold() != key
                and cleaned_alias.casefold() not in {a.casefold() for a in alias_list}
            ):
                alias_list.append(cleaned_alias)
            if len(alias_list) >= MAX_ALIASES_PER_REQ:
                break

        first_pos = occurrences[0]["start"] if occurrences else len(source_text) + len(skill_entries)
        primary = best_occ or {
            "start": None,
            "end": None,
            "exact_text": canon,
            "snippet": "",
            "snippet_start": 0,
            "snippet_end": 0,
            "priority": "unspecified",
            "priority_basis": "none",
        }
        skill_entries.append((
            first_pos,
            {
                "id": _unique_id(f"req_skill_{_slug(canon)}"),
                "kind": "skill",
                "label": canon,
                "canonical": canon,
                "aliases": alias_list,
                "priority": primary["priority"],
                "priority_basis": primary["priority_basis"],
                "source": "jd",
                "start": primary["start"],
                "end": primary["end"],
                "exact_text": primary["exact_text"],
                "snippet": primary["snippet"],
                "snippet_start": primary["snippet_start"],
                "snippet_end": primary["snippet_end"],
                "occurrences": occurrences,
                "scoring_linked": skills_scored,
                "scoring_signals": skill_signals,
                "min_years": None,
                "degree_type": None,
                "note": (
                    None
                    if skills_scored
                    else "Legacy mode does not weight JD skills directly (only cross_encoder × category factor)."
                ),
            },
        ))

    skill_entries.sort(key=lambda pair: pair[0])
    requirements.extend(item for _, item in skill_entries)

    # 2. Explicit experience-year requirements (only when stated in JD wording).
    seen_years: set[Tuple[int, int]] = set()
    for match in _JD_YEARS_RE.finditer(source_text):
        start, end = match.start(), match.end()
        if any(s <= start and end <= e for s, e in seen_years):
            continue
        exact = source_text[start:end]
        # Avoid false positives like "100-year company" or "over the past 2 years" without experience context.
        line_idx, _, _, line_text = _find_line_for_offset(line_spans, start)
        if not re.search(r"\b(?:experience|exp|background|working|engineering|years?\+|minimum|at\s+least)\b", exact + " " + line_text, re.IGNORECASE):
            continue
        range_m = _JD_YEARS_RANGE_RE.match(exact)
        min_years = float(range_m.group(1)) if range_m else float(match.group(1))
        if min_years <= 0 or min_years > 40:
            continue
        seen_years.add((start, end))
        prio, basis = _priority_at_offset(line_spans, line_priority_spans, start)
        snippet, s_start, s_end = _make_snippet(source_text, start, end)
        years_label = f"{int(min_years) if min_years.is_integer() else min_years}+ years experience"
        requirements.append({
            "id": _unique_id(f"req_years_{str(int(min_years) if min_years.is_integer() else min_years).replace('.', '_')}"),
            "kind": "experience_years",
            "label": years_label,
            "canonical": str(min_years),
            "aliases": [],
            "priority": prio,
            "priority_basis": basis,
            "source": "jd",
            "start": start,
            "end": end,
            "exact_text": exact,
            "snippet": snippet,
            "snippet_start": s_start,
            "snippet_end": s_end,
            "occurrences": [{
                "start": start,
                "end": end,
                "exact_text": exact,
                "snippet": snippet,
                "snippet_start": s_start,
                "snippet_end": s_end,
                "priority": prio,
                "priority_basis": basis,
            }],
            "scoring_linked": False,
            "scoring_signals": [],
            "min_years": min_years,
            "degree_type": None,
            "note": "Extracted from JD wording. TriadRank's scoring formula does not separately weight years of experience.",
        })

    # 3. Explicit education requirements (only when stated in JD wording).
    seen_degrees: set[str] = set()
    for line_idx, (line_start, _, line_text) in enumerate(line_spans):
        for deg_key, deg_label, deg_re in _DEGREE_SPECS:
            m = deg_re.search(line_text)
            if not m or deg_key in seen_degrees:
                continue
            seen_degrees.add(deg_key)
            start = line_start + m.start()
            end = line_start + m.end()
            exact = source_text[start:end]
            prio, basis = _priority_at_offset(line_spans, line_priority_spans, start)
            snippet, s_start, s_end = _make_snippet(source_text, start, end)
            requirements.append({
                "id": _unique_id(f"req_edu_{deg_key}"),
                "kind": "education",
                "label": deg_label,
                "canonical": deg_key,
                "aliases": [],
                "priority": prio,
                "priority_basis": basis,
                "source": "jd",
                "start": start,
                "end": end,
                "exact_text": exact,
                "snippet": snippet,
                "snippet_start": s_start,
                "snippet_end": s_end,
                "occurrences": [{
                    "start": start,
                    "end": end,
                    "exact_text": exact,
                    "snippet": snippet,
                    "snippet_start": s_start,
                    "snippet_end": s_end,
                    "priority": prio,
                    "priority_basis": basis,
                }],
                "scoring_linked": False,
                "scoring_signals": [],
                "min_years": None,
                "degree_type": deg_key,
                "note": "Extracted from JD wording. TriadRank's scoring formula does not separately weight education.",
            })

    req_count = sum(1 for r in requirements if r["priority"] == "required")
    pref_count = sum(1 for r in requirements if r["priority"] == "preferred")
    unspec_count = sum(1 for r in requirements if r["priority"] == "unspecified")
    skill_count = sum(1 for r in requirements if r["kind"] == "skill")

    return {
        "source_text": source_text,
        "encoding": "unicode_codepoints",
        "truncated": truncated,
        "redacted": redacted,
        "requirements": requirements,
        "skill_count": skill_count,
        "required_count": req_count,
        "preferred_count": pref_count,
        "unspecified_count": unspec_count,
        "limitations": (
            "Requirements are extracted deterministically from explicit JD wording and SkillTrie aliases. "
            "No requirements are invented; unspecified items reflect absent header/inline priority cues. "
            "Years and education are shown for review only and are not separately weighted by TriadRank."
        ),
    }


def _classify_context(text: str, start: int, end: int) -> ContextKind:
    """Classify a resume match span as negated, demonstrated, or mentioned within its local clause."""
    line_start = text.rfind("\n", 0, start)
    line_start = 0 if line_start == -1 else line_start + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end == -1 else line_end
    line = text[line_start:line_end]

    rel_start = start - line_start
    rel_end = end - line_start
    clauses = _split_clauses(line, split_inline_headers=True)
    clause_start, clause_end = 0, len(line)
    for cs, ce in clauses:
        if cs <= rel_start < ce:
            clause_start, clause_end = cs, ce
            break

    clause = line[clause_start:clause_end]
    left_clause = line[max(clause_start, rel_start - 120):rel_start]
    right_clause = line[rel_end:min(clause_end, rel_end + 80)]

    # Postposed negation check (anchored immediately after match so a later skill's ": none" cannot spill back).
    if _POSTPOSED_NEGATION_RE.search(right_clause):
        return "negated"

    # Left-hand negation check within the same clause (stop spillover if a positive
    # action verb appears after a comma or the skill has an immediate positive quantifier).
    if not _RIGHT_POSITIVE_OVERRIDE_RE.search(right_clause):
        neg_matches = list(_NEGATION_RE.finditer(left_clause))
        if neg_matches:
            tail = left_clause[neg_matches[-1].end():]
            if not ("," in tail and _DEMONSTRATED_RE.search(tail.split(",", 1)[1])):
                return "negated"
        elif re.search(r"[,/]\s*(?:or\s+|and\s+|nor\s+)?$", left_clause, re.IGNORECASE):
            if _NEGATION_WITHIN_CLAUSE_NEGATED_LIST_RE.search(left_clause):
                if not _DEMONSTRATED_RE.search(left_clause[left_clause.find(",") + 1:] if "," in left_clause else ""):
                    return "negated"

    # Bare skills list clauses count as mentions, not demonstrated experience.
    if _SKILL_LIST_HEADER_RE.match(clause):
        return "mentioned"

    # Check only the local clause (never the entire flattened PDF line) for demonstrated cues.
    if _DEMONSTRATED_RE.search(clause):
        return "demonstrated"

    return "mentioned"


def _sanitize_pages(pages: Optional[Sequence[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], bool]:
    sanitized_pages: List[Dict[str, Any]] = []
    any_redacted = False
    for entry in pages or []:
        page_num = entry.get("page")
        page_text = entry.get("text", "")
        if not isinstance(page_num, int) or page_num < 1 or not page_text:
            continue
        clean, was_redacted = redact_contacts(page_text)
        any_redacted = any_redacted or was_redacted
        sanitized_pages.append({"page": page_num, "text": clean})
    return sanitized_pages, any_redacted


def _locate_on_page(
    match_text: str,
    doc_snippet: str,
    sanitized_pages: Sequence[Dict[str, Any]],
    occurrence_index: int = 0,
) -> Tuple[Optional[int], Optional[Tuple[str, int, int]]]:
    """Locate a match on its 1-indexed PDF page using exact or context-scored matching."""
    if not sanitized_pages or not match_text:
        return None, None

    pattern = _skill_boundary_pattern(match_text)
    candidates: List[Tuple[int, str, int, int, int]] = []  # (page, snippet, s_start, s_end, overlap_score)
    doc_tokens = set(re.findall(r"[a-z0-9]+", doc_snippet.casefold()))

    for page_obj in sanitized_pages:
        page_num = page_obj["page"]
        p_text = page_obj["text"]
        for m in pattern.finditer(p_text):
            p_snip, s_start, s_end = _make_snippet(p_text, m.start(), m.end())
            p_tokens = set(re.findall(r"[a-z0-9]+", p_snip.casefold()))
            overlap = len(doc_tokens & p_tokens)
            candidates.append((page_num, p_snip, s_start, s_end, overlap))

    if not candidates:
        return None, None

    # Prefer highest context token overlap; break ties by occurrence index.
    best_overlap = max(c[4] for c in candidates)
    best_group = [c for c in candidates if c[4] == best_overlap]
    chosen = best_group[min(occurrence_index, len(best_group) - 1)]
    return chosen[0], (chosen[1], chosen[2], chosen[3])


_STATUS_ORDER: Dict[EvidenceStatus, int] = {
    "demonstrated": 3,
    "mentioned": 2,
    "negated": 1,
    "unknown": 0,
}


def build_candidate_evidence(
    resume_text: str,
    jd_evidence: Dict[str, Any],
    extractor: Any = None,
    score_breakdown: Optional[Breakdown] = None,
    category_predicted: str = "",
    category_target: str = "",
    category_confidence: float = 0.0,
    category_factor: float = 1.0,
    job_keywords: Optional[set[str]] = None,
    matched_job_skills: Optional[Sequence[str]] = None,
    pages: Optional[Sequence[Dict[str, Any]]] = None,
    experience_years: float = 0.0,
    education: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build contact-redacted, source-linked evidence for one ranked candidate."""
    sanitized_resume, doc_redacted = redact_contacts(resume_text)
    sanitized_pages, pages_redacted = _sanitize_pages(pages)
    redacted = doc_redacted or pages_redacted
    has_pages = len(sanitized_pages) > 0

    requirements = jd_evidence.get("requirements", []) or []
    skill_req_keys = [
        r["canonical"].casefold()
        for r in requirements
        if r["kind"] == "skill"
    ]
    raw_spans = _safe_extract_spans(
        extractor,
        sanitized_resume,
        [r["canonical"] for r in requirements if r["kind"] == "skill"],
    )
    spans_by_skill: Dict[str, List[Dict[str, Any]]] = {}
    for span in raw_spans:
        key = str(span.get("skill", "")).strip().casefold()
        if key in skill_req_keys:
            spans_by_skill.setdefault(key, []).append(span)

    # Also ensure fallback matches for any skill that Phase 1 matched (handles custom extractors).
    matched_set = {s.strip().casefold() for s in (matched_job_skills or []) if s.strip()}
    for req in requirements:
        if req["kind"] == "skill":
            key = req["canonical"].casefold()
            if key not in spans_by_skill:
                extra = _find_fallback_skill_spans(sanitized_resume, [req["canonical"], *req.get("aliases", [])])
                if extra:
                    spans_by_skill[key] = extra

    requirement_evidence: List[Dict[str, Any]] = []
    skill_req_ids: List[str] = []

    for req in requirements:
        kind = req["kind"]
        if kind == "skill":
            skill_req_ids.append(req["id"])
            canon = req["canonical"]
            canon_key = canon.casefold()
            spans = spans_by_skill.get(canon_key, [])

            if not spans:
                requirement_evidence.append({
                    "requirement_id": req["id"],
                    "kind": "skill",
                    "label": req["label"],
                    "priority": req["priority"],
                    "status": "unknown",
                    "match_type": "none",
                    "matched_surface": None,
                    "scoring_linked": req["scoring_linked"],
                    "scoring_signals": req["scoring_signals"],
                    "excerpts": [],
                    "note": "No evidence found in résumé text. This leaves candidate experience unknown (not rejected).",
                    "score_caveat": None,
                })
                continue

            excerpts: List[Dict[str, Any]] = []
            best_status: EvidenceStatus = "unknown"
            best_match_type: MatchType = "none"
            best_surface: Optional[str] = None
            has_non_negated = False

            for idx, span in enumerate(spans):
                s_start_doc = int(span["start"])
                s_end_doc = int(span["end"])
                surface = sanitized_resume[s_start_doc:s_end_doc]
                ctx = _classify_context(sanitized_resume, s_start_doc, s_end_doc)
                if ctx != "negated":
                    has_non_negated = True
                m_type: MatchType = "exact" if surface.strip().casefold() == canon_key else "alias"

                doc_snip, rel_start, rel_end = _make_snippet(sanitized_resume, s_start_doc, s_end_doc)
                page_num, page_info = _locate_on_page(surface, doc_snip, sanitized_pages, idx)
                if page_info is not None:
                    snip, rel_start, rel_end = page_info
                    match_text = snip[rel_start:rel_end]
                else:
                    snip = doc_snip
                    match_text = surface

                if len(excerpts) < MAX_EXCERPTS_PER_REQ:
                    excerpts.append({
                        "snippet": snip,
                        "snippet_start": rel_start,
                        "snippet_end": rel_end,
                        "match_text": match_text,
                        "page": page_num,
                        "page_available": page_num is not None,
                        "context_kind": ctx,
                        "match_type": m_type,
                    })

                status_candidate: EvidenceStatus = ctx
                if _STATUS_ORDER[status_candidate] > _STATUS_ORDER[best_status]:
                    best_status = status_candidate
                    best_match_type = m_type
                    best_surface = surface
                elif best_match_type == "alias" and m_type == "exact" and status_candidate == best_status:
                    best_match_type = "exact"
                    best_surface = surface

            score_caveat = None
            note = None
            if best_status == "negated" and not has_non_negated:
                note = "Candidate text appears to negate experience with this skill; review manually."
                if canon_key in matched_set and req["scoring_linked"]:
                    score_caveat = (
                        "Counted as a lexical mention by Tier 3 SkillTrie; context appears negated."
                    )
            elif best_status == "mentioned":
                note = "Mentioned without clear action/production context in the same line or clause."

            requirement_evidence.append({
                "requirement_id": req["id"],
                "kind": "skill",
                "label": req["label"],
                "priority": req["priority"],
                "status": best_status,
                "match_type": best_match_type,
                "matched_surface": best_surface,
                "scoring_linked": req["scoring_linked"],
                "scoring_signals": req["scoring_signals"],
                "excerpts": excerpts,
                "note": note,
                "score_caveat": score_caveat,
            })

        elif kind == "experience_years":
            min_years = float(req["min_years"] or 0.0)
            dur_matches = list(_RESUME_DURATION_RE.finditer(sanitized_resume))
            excerpts = []
            for idx, dm in enumerate(dur_matches[:MAX_EXCERPTS_PER_REQ]):
                surface = sanitized_resume[dm.start():dm.end()]
                doc_snip, rel_start, rel_end = _make_snippet(sanitized_resume, dm.start(), dm.end())
                page_num, page_info = _locate_on_page(surface, doc_snip, sanitized_pages, idx)
                if page_info is not None:
                    snip, rel_start, rel_end = page_info
                    match_text = snip[rel_start:rel_end]
                else:
                    snip = doc_snip
                    match_text = surface
                excerpts.append({
                    "snippet": snip,
                    "snippet_start": rel_start,
                    "snippet_end": rel_end,
                    "match_text": match_text,
                    "page": page_num,
                    "page_available": page_num is not None,
                    "context_kind": "demonstrated" if (experience_years or 0) >= min_years else "mentioned",
                    "match_type": "exact",
                })

            if (experience_years or 0) >= min_years and (experience_years or 0) > 0:
                status: EvidenceStatus = "demonstrated"
                m_type: MatchType = "exact"
                note = f"Extracted ~{experience_years:g} years from stated durations/date ranges. Not separately weighted by scoring."
            elif (experience_years or 0) > 0 or excerpts:
                status = "mentioned"
                m_type = "exact"
                note = (
                    f"Extracted ~{experience_years:g} years (JD states {min_years:g}+). "
                    "Review manually — no auto-rejection is applied."
                )
            else:
                status = "unknown"
                m_type = "none"
                note = "No explicit duration or date-range evidence found. Experience remains unknown."

            requirement_evidence.append({
                "requirement_id": req["id"],
                "kind": "experience_years",
                "label": req["label"],
                "priority": req["priority"],
                "status": status,
                "match_type": m_type,
                "matched_surface": excerpts[0]["match_text"] if excerpts else None,
                "scoring_linked": False,
                "scoring_signals": [],
                "excerpts": excerpts,
                "note": note,
                "score_caveat": None,
            })

        elif kind == "education":
            deg_key = req.get("degree_type") or req["canonical"]
            deg_spec = next((spec for spec in _DEGREE_SPECS if spec[0] == deg_key), None)
            deg_matches = list(deg_spec[2].finditer(sanitized_resume)) if deg_spec else []
            excerpts = []
            for idx, dm in enumerate(deg_matches[:MAX_EXCERPTS_PER_REQ]):
                surface = sanitized_resume[dm.start():dm.end()]
                doc_snip, rel_start, rel_end = _make_snippet(sanitized_resume, dm.start(), dm.end())
                page_num, page_info = _locate_on_page(surface, doc_snip, sanitized_pages, idx)
                if page_info is not None:
                    snip, rel_start, rel_end = page_info
                    match_text = snip[rel_start:rel_end]
                else:
                    snip = doc_snip
                    match_text = surface
                excerpts.append({
                    "snippet": snip,
                    "snippet_start": rel_start,
                    "snippet_end": rel_end,
                    "match_text": match_text,
                    "page": page_num,
                    "page_available": page_num is not None,
                    "context_kind": "demonstrated",
                    "match_type": "exact",
                })

            if excerpts:
                status = "demonstrated"
                m_type = "exact"
                note = "Matching degree wording found in résumé. Not separately weighted by scoring."
            else:
                status = "unknown"
                m_type = "none"
                note = "No matching degree wording found in résumé. Education remains unknown (not rejected)."

            requirement_evidence.append({
                "requirement_id": req["id"],
                "kind": "education",
                "label": req["label"],
                "priority": req["priority"],
                "status": status,
                "match_type": m_type,
                "matched_surface": excerpts[0]["match_text"] if excerpts else None,
                "scoring_linked": False,
                "scoring_signals": [],
                "excerpts": excerpts,
                "note": note,
                "score_caveat": None,
            })

    # Link real scoring components without inventing attribution.
    jd_kw = job_keywords if job_keywords is not None else extract_keywords(jd_evidence.get("source_text", ""))
    res_kw = extract_keywords(sanitized_resume)
    shared_kw = sorted(jd_kw & res_kw)

    component_links: List[Dict[str, Any]] = []
    if score_breakdown is not None:
        for comp in score_breakdown.components:
            sig = comp.signal
            if sig == "skill_overlap":
                matched_n = sum(1 for r in requirement_evidence if r["kind"] == "skill" and r["status"] != "unknown")
                summary = (
                    f"Jaccard overlap of SkillTrie matches ({matched_n} of {len(skill_req_ids)} JD skills seen; "
                    "Tier 3 does not separate negation from mentions)."
                )
                linked_ids = list(skill_req_ids)
                kw_sample: List[str] = []
            elif sig == "skill_coverage":
                matched_n = sum(1 for r in requirement_evidence if r["kind"] == "skill" and r["status"] != "unknown")
                summary = (
                    f"Distinct JD skill coverage ({matched_n} of {len(skill_req_ids)} JD skills seen; "
                    "Tier 3 does not separate negation from mentions)."
                )
                linked_ids = list(skill_req_ids)
                kw_sample = []
            elif sig == "keyword_overlap":
                summary = (
                    f"Jaccard overlap over {len(shared_kw)} shared lowercase keyword token(s) "
                    "(excludes stopwords and tokens under 3 letters)."
                )
                linked_ids = []
                kw_sample = shared_kw[:MAX_KEYWORD_SAMPLE]
            elif sig == "category":
                target_label = category_target or "target"
                summary = (
                    f"CategoryEncoder predicted {category_predicted} ({category_confidence * 100:.1f}% softmax) "
                    f"vs {target_label} → factor {category_factor:.4f}. No token-level attribution is produced."
                )
                linked_ids = []
                kw_sample = []
            else:  # cross_encoder
                summary = (
                    "MultiHeadCrossEncoder regression score (raw_score). "
                    "Token-level attribution is not produced by this model."
                )
                linked_ids = []
                kw_sample = []

            component_links.append({
                "signal": sig,
                "value": round(float(comp.value), 4),
                "weight": round(float(comp.weight), 4),
                "contribution": round(float(comp.contribution), 4),
                "linked_requirement_ids": linked_ids,
                "matched_keywords_sample": kw_sample,
                "evidence_summary": summary,
            })

    return {
        "encoding": "unicode_codepoints",
        "source_available": True,
        "page_numbers_available": has_pages,
        "page_count": len(sanitized_pages) if has_pages else None,
        "redacted": redacted,
        "requirements": requirement_evidence,
        "component_links": component_links,
        "limitations": (
            "Excerpts are contact-redacted snippets anchored by Unicode code-point offsets. "
            "Demonstrated/mentioned/negated labels are rule-based cues for reviewer triage; "
            "missing evidence is always marked unknown with no auto-rejection. "
            "CategoryEncoder and CrossEncoder do not expose token-level attribution."
        ),
    }
