"""Opt-in v2 candidate mitigation pipeline for Phase 5 quality review follow-up.

Addresses specific limitations surfaced in Phase 5 v1 without modifying v1
artifacts, live defaults, config files, model weights, or historical evidence:

  1. Avoids relying on IT-specific action verbs alone by using structural
     section-aware corroboration (Experience / Projects narrative lines) plus
     a broad cross-domain verb/experience fallback for header-less text.
  2. Conservatively preserves short structured resumes (3-tier evidence:
     demonstrated=1.0, structured_preserved=0.75, uncorroborated_dump=0.25)
     instead of crushing terse verb-less resumes to 0.25 alongside keyword dumps.
  3. Adds an optional, general, non-hardcoded JD-guided extraction augmentation
     using orthographic (mixed-case, technical symbol, acronym) and syntactic
     requirement-list cues — zero hardcoded skill dictionaries or benchmark terms.
  4. Keeps all v2 flags OFF by default and strictly opt-in.

Design principle — NO tuning on benchmark data:
  All constants (uncorroborated_mention_weight=0.25, terse_preserved_weight=0.75)
  and structural rules are fixed *a priori*.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch

from config import config
from data.loaders import clean_resume_text, load_inference_batch, validate_category
from models.extractor import merge_extracted_skills
from pipeline.evidence import (
    _classify_context,
    _find_fallback_skill_spans,
    _safe_extract_spans,
    _skill_boundary_pattern,
    _split_clauses,
)
from pipeline.inference import CandidateResult, TriadRankPipeline
from pipeline.scoring import Features, JobFeatures, skill_set
from scripts.phase5_quality.mitigation import (
    DEFAULT_UNCORROBORATED_MENTION_WEIGHT,
    NeuralOutputCache,
    canonicalize_resume_formatting,
    strip_identity_and_contacts,
)

# Fixed a priori constants (NOT tuned on benchmarks or test CSVs).
DEFAULT_V2_UNCORROBORATED_WEIGHT = DEFAULT_UNCORROBORATED_MENTION_WEIGHT  # 0.25
DEFAULT_V2_TERSE_PRESERVED_WEIGHT = 0.75

# Generic section classification (domain-agnostic).
_SECTION_HEADER_MAP: Dict[str, str] = {
    # experience
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "relevant experience": "experience",
    "employment": "experience",
    "employment history": "experience",
    "work history": "experience",
    "career history": "experience",
    "roles": "experience",
    "positions": "experience",
    "clinical experience": "experience",
    "teaching experience": "experience",
    "practice": "experience",
    # projects
    "projects": "projects",
    "selected projects": "projects",
    "project experience": "projects",
    "technical projects": "projects",
    "academic projects": "projects",
    "open source": "projects",
    "labs": "projects",
    "casework": "projects",
    # summary / notes
    "summary": "summary",
    "professional summary": "summary",
    "executive summary": "summary",
    "career summary": "summary",
    "objective": "summary",
    "profile": "summary",
    "overview": "summary",
    "about": "summary",
    "highlights": "summary",
    "note": "summary",
    "notes": "summary",
    "additional information": "summary",
    # skills
    "skills": "skills",
    "technical skills": "skills",
    "core competencies": "skills",
    "competencies": "skills",
    "technologies": "skills",
    "tech stack": "skills",
    "tools": "skills",
    "languages": "skills",
    "frameworks": "skills",
    "software": "skills",
    "systems": "skills",
    "platforms": "skills",
    "areas of expertise": "skills",
    "expertise": "skills",
    "specialties": "skills",
    # explicit keywords dump
    "keywords": "keywords",
    "ats keywords": "keywords",
    "target role keywords": "keywords",
    "search keywords": "keywords",
    "tags": "keywords",
    # certifications / licenses
    "certifications": "certifications",
    "certification": "certifications",
    "licenses": "certifications",
    "license": "certifications",
    "credentials": "certifications",
    "licenses and certifications": "certifications",
    "licenses & certifications": "certifications",
    "bar admissions": "certifications",
    # education
    "education": "education",
    "academic background": "education",
    "degrees": "education",
    "training": "education",
    # other
    "references": "other",
    "awards": "other",
    "publications": "other",
    "volunteer": "other",
    "interests": "other",
    "hobbies": "other",
    "contact": "other",
}

_SECTION_LINE_RE = re.compile(r"^\s*(?:[#*_\-•]+\s*)?([A-Za-z][A-Za-z &/\-]{1,40}?)\s*:(.*)$")
_EXPLICIT_DUMP_PREFIX_RE = re.compile(
    r"(?i)(?:^|\b)(?:keywords|ats\s+keywords|target\s+role(?:\s+keywords)?|search\s+keywords)\s*[:\-–—.]"
)
_REPEATED_SUMMARY_DUMP_RE = re.compile(r"(?i)^\s*summary\s*:\s*summary\s*:")
_INLINE_SKILL_LIST_RE = re.compile(
    r"^\s*(?:[-•*]\s*)?(?:technical\s+)?(?:skills?|technologies|tech\s+stack|core\s+competencies|tools|frameworks|languages|keywords|ats\s+keywords)\s*[:\-–—]",
    re.IGNORECASE,
)

# Extended negation patterns beyond Phase 3's _classify_context (general English only).
_EXTRA_LEFT_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:prior\s+|production\s+|hands[\s\-]on\s+|direct\s+|formal\s+)?"
    r"(?:experience|exposure|knowledge|background|proficiency|training|certification|license|familiarity)"
    r"(?:\s+(?:with|in|to|of|using))?|"
    r"none\s+(?:with|in|for|using)|"
    r"not\s+(?:familiar|experienced|proficient|versed|comfortable|certified|licensed|trained|exposed)"
    r"(?:\s+(?:with|in|to|on))?|"
    r"unfamiliar\s+(?:with|to)|"
    r"lack(?:s|ed|ing)?\s+(?:any\s+)?(?:experience|exposure|knowledge|skills?|proficiency|training|background)"
    r"(?:\s+(?:with|in|to|of))?|"
    r"without\s+(?:any\s+)?(?:prior\s+)?(?:experience|exposure|knowledge|background|proficiency|training|skills?)"
    r"(?:\s+(?:with|in|to|of))?|"
    r"never\s+(?:used|worked\s+with|deployed|configured|managed|operated|implemented|handled|touched|applied)|"
    r"(?:0|zero)(?:\.0+)?\s*(?:years?|yrs?)(?:\s+of\s+experience)?\s+(?:with|in|using)"
    r")\b",
    re.IGNORECASE,
)
_EXTRA_LIST_NEG_TRIGGER_RE = re.compile(
    r"\b(?:no|none|lack(?:s|ed|ing)?|without|never|not\s+(?:familiar|proficient|experienced|certified|licensed|trained))\b",
    re.IGNORECASE,
)
_EXTRA_POSTPOSED_NEG_RE = re.compile(
    r"^\s*(?:"
    r"[:\-–—]\s*(?:0(?:\.0+)?\+?\s*(?:years?|yrs?)|zero|none|n/?a|nil|no(?:\s+(?:experience|exposure|knowledge))?)(?:\s|$|[.,;!?)\]])|"
    r"[\(\[]\s*(?:0(?:\.0+)?\+?\s*(?:years?|yrs?)|zero|none|n/?a|nil|no(?:\s+experience)?)\s*[\)\]]|"
    r"(?:is|are|was|were)\s+(?:not\s+(?:used|applicable|required|known)|none|absent|lacking)\b"
    r")",
    re.IGNORECASE,
)
_RIGHT_POSITIVE_CUE_RE = re.compile(
    r"^\s*[:\-–—]\s*(?:[1-9]\d*(?:\.\d+)?\+?\s*(?:years?|yrs?)|yes|proficient|expert|strong|advanced|intermediate|certified|licensed)\b",
    re.IGNORECASE,
)

# Broad cross-domain action/responsibility fallback (used ONLY when no section header is present).
_CROSS_DOMAIN_DEMONSTRATED_RE = re.compile(
    r"\b(?:"
    r"built|designed|developed|deployed|implemented|architected|engineered|maintained|led|managed|"
    r"migrated|optimized|automated|shipped|created|administered|configured|integrated|delivered|"
    r"authored|operated|scaled|owned|ran|prepared|reviewed|performed|completed|conducted|executed|"
    r"supported|assisted|coordinated|processed|resolved|reconciled|audited|verified|validated|"
    r"tracked|monitored|analyzed|analysed|forecasted|modeled|modelled|reported|presented|drafted|"
    r"negotiated|scheduled|organized|organised|facilitated|trained|coached|recruited|onboarded|"
    r"oversaw|directed|supervised|planned|produced|improved|streamlined|documented|filed|booked|"
    r"billed|coded|triaged|charted|assessed|inspected|tested|diagnosed|repaired|installed|"
    r"commissioned|procured|sourced|closed|advised|counseled|counselled|represented|litigated|"
    r"investigated|complied|enforced|passed|achieved|reduced|increased|grew|saved|launched|"
    r"published|handled|ensured|partnered|collaborated|governed|controls?|utiliz(?:ed|ing)|used|"
    r"worked\s+(?:on|with|in|across)|experienced\s+(?:in|with)|proficient\s+(?:in|with)|"
    r"specializ(?:ed|ing)\s+in|certified\s+(?:in|on)|licensed\s+(?:in|for)|"
    r"\d+(?:\.\d+)?\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|in|with|using)"
    r")\b",
    re.IGNORECASE,
)

_YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-–—]\s*(?:(?:19|20)\d{2}|present|current|now)\b", re.IGNORECASE)

# Generic stopwords for role-title alignment and JD-guided extraction filtering
# (NO domain-specific skill dictionaries or benchmark terms).
_ROLE_STOPWORDS = frozenset({
    "senior", "junior", "lead", "staff", "principal", "chief", "head", "associate", "assistant",
    "entry", "level", "mid", "experienced", "motivated", "seeking", "applying", "target", "role",
    "position", "title", "roles", "summary", "profile", "objective", "overview", "experience",
    "work", "history", "professional", "years", "year", "with", "from", "that", "this", "have",
    "been", "will", "would", "could", "should", "your", "their", "about", "into", "over", "under",
    "more", "most", "strong", "skills", "skill", "ability", "team", "teams", "company", "corp",
    "systems", "technologies", "solutions", "group", "services", "management", "operations",
    "specialist", "generalist", "coordinator", "manager", "director", "engineer", "developer",
    "analyst", "consultant", "advisor", "administrator", "officer", "clerk", "intern", "worker",
    "keywords", "education", "degree", "bachelor", "master", "certification", "certifications",
    "license", "licenses", "present", "current", "requiring", "requires", "required", "preferred",
    "plus", "must", "good", "excellent", "knowledge", "proficiency", "hands", "using", "across",
    "building", "leading", "owning", "focusing", "focused", "based", "related", "including",
    "such", "other", "both", "also", "well", "high", "large", "small", "multi", "full", "part",
    "time", "remote", "hybrid", "onsite", "salary", "bonus", "benefits", "location", "responsibilities",
    "qualifications", "minimum", "basic", "essential", "nice", "preferred", "ideal", "candidate",
})

# Prose acronyms to exclude from JD orthographic acronym extraction.
_PROSE_ACRONYMS = frozenset({
    "US", "UK", "EU", "ID", "OR", "AND", "THE", "FOR", "NOT", "NA", "TBD", "TBA", "ETA",
    "CEO", "CTO", "CFO", "COO", "CMO", "CIO", "VP", "SVP", "EVP", "SR", "JR", "II", "III", "IV",
    "AM", "PM", "EST", "PST", "CST", "MST", "UTC", "GMT", "MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN",
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    "JD", "CV", "PDF", "URL", "FAQ", "EOD", "EOM", "EOQ", "EOY", "ASAP", "FYI", "REF", "REQ",
    "MIN", "MAX", "QTY", "ETC", "INC", "LLC", "LTD", "CORP", "CO", "ST", "RD", "AVE", "BLVD",
    "BOX", "EXT", "TEL", "FAX", "ZIP", "USA", "DOB", "EEO", "ADA",  # wait — remove ADA? ADA is a real HR compliance acronym!
}) - {"ADA"}

# Grammar-anchored JD requirement list introducers (purely syntactic, domain-agnostic).
_JD_LIST_INTRO_RE = re.compile(
    r"(?i)(?:\b(?:requiring|requires|must\s+have|needs?|skills?\s*:|technologies\s*:|tech\s+stack\s*:|"
    r"tools?\s*:|platforms?\s*:|experience\s+(?:in|with)|proficiency\s+(?:in|with)|"
    r"proficient\s+(?:in|with)|knowledge\s+of|familiar(?:ity)?\s+with|expertise\s+in|"
    r"hands[\s\-]on\s+(?:experience\s+)?(?:with|in)|background\s+in|certification\s+in|"
    r"certified\s+in|exposure\s+to)\s+)"
    r"([^\n;!?]{3,220}?)(?=[.;!?\n]|$)",
)
_LIST_LEADING_NOISE_RE = re.compile(r"(?i)^(?:and|or|both|either|a|an|the|such\s+as|including|like|e\.g\.|in|with)\s+")
_LIST_TRAILING_NOISE_RE = re.compile(
    r"(?i)\s+(?:experience|skills?|knowledge|proficiency|expertise|background|preferred|required|"
    r"plus|optional|bonus|etc|and\s+more|is\s+a\s+plus|are\s+a\s+plus|is\s+required|are\s+required)\.?$"
)
_GENERIC_LIST_FILLER = frozenset({
    "and", "or", "etc", "more", "other", "similar", "related", "equivalent", "strong", "solid",
    "deep", "proven", "excellent", "good", "effective", "advanced", "basic", "working", "modern",
    "enterprise", "scalable", "reliable", "production", "cloud", "data", "software", "systems",
    "processes", "workflows", "tools", "platforms", "frameworks", "languages", "skills",
    "experience", "ability", "communication", "collaboration", "teamwork", "leadership",
    "problem", "solving", "analysis", "reporting", "documentation", "operations", "compliance",
    "management", "support", "design", "development", "testing", "engineering", "planning",
    "years", "year", "degree", "bachelor", "master", "phd", "diploma", "certification",
    "role", "team", "work", "company", "business", "client", "clients", "customer", "customers",
    "stakeholders", "environment", "projects", "project", "programs", "program", "standards",
    "regulations", "policies", "procedures", "metrics", "analytics", "automation", "optimization",
    "preferred", "required", "bonus", "plus", "optional", "must", "have", "nice", "candidate",
    "candidates", "applicant", "applicants", "least", "minimum", "plus", "hands-on", "hands on",
})
_MIXED_CASE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./\-&])[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*(?![A-Za-z0-9_/\-&])(?!\.[A-Za-z0-9_])"
)
_ACRONYM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9./\-&])([A-Z][A-Z0-9]*(?:-[A-Z0-9]{1,8})?)(?![A-Za-z0-9/\-&])(?!\.[A-Za-z0-9_])"
)
_SYMBOL_TECH_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"[A-Za-z]{1,10}(?:\+\+|#)|"
    r"\.[A-Za-z]{2,8}|"
    r"[A-Za-z][A-Za-z0-9]*\.[jJ][sS]|"
    r"[A-Z]{1,6}&[A-Z]{1,6}|"
    r"[A-Za-z]{2,8}/[A-Za-z]{2,10}"
    r")(?![A-Za-z0-9])"
)
_PROSE_SLASH_PAIRS = frozenset({
    "and/or", "or/and", "his/her", "he/she", "yes/no", "w/o", "n/a", "m/f", "on/off",
    "day/night", "full/part", "internal/external", "local/remote", "in/out", "b2b/b2c",
    "written/verbal", "verbal/written", "short/long", "front/back", "up/down",
})
_PROSE_DOT_EXTS = frozenset({".com", ".org", ".net", ".edu", ".gov", ".io", ".ai", ".test", ".pdf", ".doc", ".docx", ".csv", ".txt", ".json"})
_COMMON_DOT_SKILL_ALLOW = frozenset({".net"})
_PURE_GERUND_OR_ADVERB_RE = re.compile(r"^[a-z]+(?:ing|ly|tion|ment|ness)$")


@dataclass(frozen=True)
class CandidateMitigationV2Config:
    """Opt-in feature flags for Phase 5 v2 candidate quality mitigations.

    All flags default to ``False`` (exact baseline behavior).
    """

    name: str = "baseline"
    strip_identity_header: bool = False
    canonicalize_formatting: bool = False
    filter_negated_skills: bool = False
    enable_domain_agnostic_corroboration: bool = False
    preserve_terse_structured: bool = False
    enable_jd_guided_extraction: bool = False
    uncorroborated_mention_weight: float = DEFAULT_V2_UNCORROBORATED_WEIGHT
    terse_preserved_weight: float = DEFAULT_V2_TERSE_PRESERVED_WEIGHT
    exclude_negated_skill_keywords: bool = True

    def __post_init__(self) -> None:
        for field_name in ("uncorroborated_mention_weight", "terse_preserved_weight"):
            val = float(getattr(self, field_name))
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{field_name} must lie in [0, 1], got {val}")
        if self.terse_preserved_weight < self.uncorroborated_mention_weight:
            raise ValueError(
                "terse_preserved_weight must be >= uncorroborated_mention_weight"
            )

    def is_baseline(self) -> bool:
        return not (
            self.strip_identity_header
            or self.canonicalize_formatting
            or self.filter_negated_skills
            or self.enable_domain_agnostic_corroboration
            or self.preserve_terse_structured
            or self.enable_jd_guided_extraction
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def v2_baseline_config() -> CandidateMitigationV2Config:
    return CandidateMitigationV2Config(name="baseline")


def candidate_v2_config() -> CandidateMitigationV2Config:
    """Full opt-in v2 candidate (fixed *a priori* constants, no benchmark tuning)."""
    return CandidateMitigationV2Config(
        name="candidate_v2",
        strip_identity_header=True,
        canonicalize_formatting=True,
        filter_negated_skills=True,
        enable_domain_agnostic_corroboration=True,
        preserve_terse_structured=True,
        enable_jd_guided_extraction=True,
        uncorroborated_mention_weight=DEFAULT_V2_UNCORROBORATED_WEIGHT,
        terse_preserved_weight=DEFAULT_V2_TERSE_PRESERVED_WEIGHT,
        exclude_negated_skill_keywords=True,
    )


def v2_context_only_config() -> CandidateMitigationV2Config:
    """Ablation: v2 section-aware corroboration + terse preservation, baseline SkillTrie only."""
    return CandidateMitigationV2Config(
        name="v2_context_only",
        strip_identity_header=True,
        canonicalize_formatting=True,
        filter_negated_skills=True,
        enable_domain_agnostic_corroboration=True,
        preserve_terse_structured=True,
        enable_jd_guided_extraction=False,
        uncorroborated_mention_weight=DEFAULT_V2_UNCORROBORATED_WEIGHT,
        terse_preserved_weight=DEFAULT_V2_TERSE_PRESERVED_WEIGHT,
        exclude_negated_skill_keywords=True,
    )


def v2_extraction_only_config() -> CandidateMitigationV2Config:
    """Ablation: general JD-guided extraction augmentation + identity/format/negation, no dampening."""
    return CandidateMitigationV2Config(
        name="v2_extraction_only",
        strip_identity_header=True,
        canonicalize_formatting=True,
        filter_negated_skills=True,
        enable_domain_agnostic_corroboration=False,
        preserve_terse_structured=False,
        enable_jd_guided_extraction=True,
        exclude_negated_skill_keywords=True,
    )


def preprocess_resume_text_v2(
    text: str,
    cfg: CandidateMitigationV2Config,
) -> Tuple[str, Dict[str, Any]]:
    current = text or ""
    meta: Dict[str, Any] = {
        "name_line_stripped": False,
        "contact_lines_stripped": 0,
        "inline_contacts_stripped": 0,
        "formatting_canonicalized": False,
    }
    if cfg.canonicalize_formatting:
        current = canonicalize_resume_formatting(current)
        meta["formatting_canonicalized"] = True
    if cfg.strip_identity_header:
        current, id_meta = strip_identity_and_contacts(current)
        meta.update(id_meta)
    if cfg.canonicalize_formatting:
        current = canonicalize_resume_formatting(current)
    return current, meta


def _strip_negated_skill_tokens(text: str, negated_skills: Sequence[str]) -> str:
    if not negated_skills:
        return text
    updated = text
    for skill in negated_skills:
        s = skill.strip()
        if not s:
            continue
        pat = _skill_boundary_pattern(s)
        updated = pat.sub(" ", updated)
    return updated


def _is_comma_dense_list(text: str, min_items: int = 4) -> bool:
    """True when ``text`` resembles a bare comma-separated list of short items."""
    body = re.sub(r"^\s*(?:[-•*]\s*)?[A-Za-z ]{1,30}:\s*", "", text).strip()
    body = re.sub(r"(?i)^summary\s*:\s*", "", body).strip()
    body = re.sub(r"(?i)^target\s+role[^.:]*[.:]\s*", "", body).strip()
    if body.count(",") < (min_items - 1):
        return False
    parts = [p.strip(" .;\t") for p in body.split(",") if p.strip(" .;\t")]
    if len(parts) < min_items:
        return False
    word_counts = [len(p.split()) for p in parts]
    short_ratio = sum(1 for wc in word_counts if wc <= 4) / len(word_counts)
    return short_ratio >= 0.8


def parse_resume_sections(text: str) -> List[Dict[str, Any]]:
    """Annotate each line with (start, end, text, section, is_header_only, is_inline_header)."""
    lines: List[Dict[str, Any]] = []
    current_section = "header"
    pos = 0
    for raw_line in (text or "").split("\n"):
        start = pos
        end = pos + len(raw_line)
        pos = end + 1
        stripped = raw_line.strip()
        if not stripped:
            lines.append({
                "start": start,
                "end": end,
                "text": raw_line,
                "section": current_section,
                "is_header_only": False,
                "is_inline_header": False,
            })
            continue

        m = _SECTION_LINE_RE.match(stripped)
        if m:
            hdr_key = re.sub(r"\s+", " ", m.group(1).strip().lower())
            mapped = _SECTION_HEADER_MAP.get(hdr_key)
            rest = m.group(2).strip()
            if mapped is not None:
                if not rest:
                    current_section = mapped
                    lines.append({
                        "start": start,
                        "end": end,
                        "text": raw_line,
                        "section": mapped,
                        "is_header_only": True,
                        "is_inline_header": False,
                    })
                    continue
                # Inline section header (e.g., "Skills: ...", "Note: ...").
                # Do NOT overwrite a previous persistent section when it's a single-line Note/Summary/Keywords.
                if mapped in ("experience", "projects"):
                    current_section = mapped
                lines.append({
                    "start": start,
                    "end": end,
                    "text": raw_line,
                    "section": mapped,
                    "is_header_only": False,
                    "is_inline_header": True,
                })
                continue

        lines.append({
            "start": start,
            "end": end,
            "text": raw_line,
            "section": current_section,
            "is_header_only": False,
            "is_inline_header": False,
        })
    return lines


def _is_narrative_experience_line(line_text: str) -> bool:
    """True when an Experience/Projects line describes work duties, not just a role title list."""
    stripped = line_text.strip()
    if not stripped:
        return False
    # Strip inline header like "Experience:" or "Roles:"
    body = re.sub(r"^\s*(?:[-•*]\s*)?(?:roles?|positions?|experience|projects?)\s*:\s*", "", stripped, flags=re.IGNORECASE).strip()
    # A role-duty line with a colon after title/date: "- Role, Company (2020 - 2024): did X, Y, Z"
    if ":" in body:
        after_colon = body.split(":", 1)[1].strip()
        if len(after_colon.split()) >= 3:
            return True
    # Otherwise require a prose sentence length beyond a brief "Title, Company" pair.
    no_dates = _YEAR_RANGE_RE.sub(" ", body)
    words = [w for w in re.findall(r"[A-Za-z]+", no_dates)]
    if len(words) >= 10:
        return True
    if _CROSS_DOMAIN_DEMONSTRATED_RE.search(body) and len(words) >= 6:
        return True
    return False


def _is_negated_span_v2(text: str, start: int, end: int) -> bool:
    """Negation check combining Phase 3's _classify_context with general English extensions."""
    if _classify_context(text, start, end) == "negated":
        return True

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

    left_clause = line[max(clause_start, rel_start - 140) : rel_start]
    right_clause = line[rel_end : min(clause_end, rel_end + 80)]

    if _EXTRA_POSTPOSED_NEG_RE.search(right_clause):
        return True

    if not _RIGHT_POSITIVE_CUE_RE.search(right_clause):
        neg_matches = list(_EXTRA_LEFT_NEGATION_RE.finditer(left_clause))
        if neg_matches:
            tail = left_clause[neg_matches[-1].end() :]
            if not ("," in tail and _CROSS_DOMAIN_DEMONSTRATED_RE.search(tail.split(",", 1)[1])):
                return True
        elif re.search(r"[,/]\s*(?:or\s+|and\s+|nor\s+)?$", left_clause, re.IGNORECASE):
            if _EXTRA_LIST_NEG_TRIGGER_RE.search(left_clause):
                # Do not spill negation past an intervening affirmative phrase after a comma.
                if not ("," in left_clause and _CROSS_DOMAIN_DEMONSTRATED_RE.search(left_clause.split(",", 1)[1])):
                    return True
    return False


def _role_tokens(text: str) -> Set[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9]{3,}", (text or "").lower())
    return {t for t in tokens if t not in _ROLE_STOPWORDS}


def _extract_jd_role_text(jd_text: str) -> str:
    """Use JD opening sentence / header line as role-domain anchor (excluding long skill lists)."""
    lines = [ln.strip() for ln in (jd_text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    first_chunk = " ".join(lines[:2])
    # Take up to first sentence break or 200 chars to focus on role title & core domain.
    m = re.search(r"[.!?\n]", first_chunk)
    head = first_chunk[: m.start()] if m else first_chunk[:200]
    # Remove trailing "requiring A, B, C" list if present so role tokens reflect the role, not just skills.
    head = re.sub(r"(?i)\b(?:requiring|requires|must\s+have)\b.*$", "", head).strip()
    return head or first_chunk[:120]


def _classify_span_v2(
    text: str,
    start: int,
    end: int,
    line_info: Mapping[str, Any],
    has_section_structure: bool,
) -> str:
    """Classify a single skill occurrence into:
    'negated' | 'demonstrated' | 'list_mention' | 'keyword_dump'.
    """
    if _is_negated_span_v2(text, start, end):
        return "negated"

    line_text = str(line_info["text"])
    sec = str(line_info["section"])
    line_start = int(line_info["start"])
    rel_start = start - line_start

    # Locate local clause.
    clauses = _split_clauses(line_text, split_inline_headers=True)
    clause = line_text
    for cs, ce in clauses:
        if cs <= rel_start < ce:
            clause = line_text[cs:ce]
            break

    # Explicit keyword dumps always count as keyword_dump.
    if sec == "keywords" or _EXPLICIT_DUMP_PREFIX_RE.search(clause) or _REPEATED_SUMMARY_DUMP_RE.search(line_text):
        return "keyword_dump"

    # Bare skills list headers (e.g., "Skills: ...").
    if _INLINE_SKILL_LIST_RE.match(clause):
        return "list_mention"

    # Comma-dense list inside summary/other/skills/certifications.
    if sec in ("skills", "certifications", "other"):
        return "list_mention"

    if sec == "summary":
        if _is_comma_dense_list(line_text, min_items=4):
            return "keyword_dump"
        if _CROSS_DOMAIN_DEMONSTRATED_RE.search(clause):
            return "demonstrated"
        return "list_mention"

    # Structural Experience / Projects corroboration (no IT-verb dependency!).
    if sec in ("experience", "projects"):
        # Pure comma-separated dump with no role/prose framing.
        if _is_comma_dense_list(line_text, min_items=5) and not _is_narrative_experience_line(line_text):
            return "list_mention"
        if _is_narrative_experience_line(line_text) or ":" in line_text or _YEAR_RANGE_RE.search(line_text):
            return "demonstrated"
        # Short terse role line inside Experience (e.g. "Python Developer, Harbor Tech."):
        return "list_mention"

    if sec == "education":
        return "list_mention"

    # Top header or section-less text.
    if _is_comma_dense_list(line_text, min_items=4):
        return "keyword_dump"
    if _CROSS_DOMAIN_DEMONSTRATED_RE.search(clause):
        return "demonstrated"
    if not has_section_structure and _is_narrative_experience_line(line_text):
        return "demonstrated"
    return "list_mention"


def _analyze_resume_structure(
    text: str,
    sections: Sequence[Mapping[str, Any]],
    jd_text: str,
) -> Dict[str, Any]:
    """Extract domain-agnostic structural signals for conservative terse preservation."""
    explicit_dump_present = False
    has_substantive_experience = False
    has_section_structure = False
    role_text_parts: List[str] = []

    for info in sections:
        sec = str(info["section"])
        ln = str(info["text"]).strip()
        if not ln:
            continue
        if sec in ("experience", "projects", "skills", "education", "certifications", "keywords"):
            has_section_structure = True
        if info["is_header_only"]:
            continue

        if sec == "keywords" or _EXPLICIT_DUMP_PREFIX_RE.search(ln) or _REPEATED_SUMMARY_DUMP_RE.search(ln):
            explicit_dump_present = True
            continue
        if sec == "summary" and _is_comma_dense_list(ln, min_items=4):
            explicit_dump_present = True
            continue

        if sec in ("experience", "projects"):
            if _is_narrative_experience_line(ln):
                has_substantive_experience = True
                # Collect title/role portion (before ":" if present) for alignment check.
                role_part = ln.split(":", 1)[0] if ":" in ln else ln
                role_text_parts.append(role_part)
            else:
                # Terse role line like "Roles: Backend Engineer, Northwind Systems."
                role_text_parts.append(ln)
        elif sec == "header" and not _is_comma_dense_list(ln, min_items=3):
            role_text_parts.append(ln)
        elif sec == "summary" and not _is_comma_dense_list(ln, min_items=3):
            # Include concise prose summary only when it isn't a bare keyword list.
            role_text_parts.append(ln)

    jd_role_tokens = _role_tokens(_extract_jd_role_text(jd_text))
    resume_role_tokens = _role_tokens(" ".join(role_text_parts))
    shared_role_tokens = sorted(jd_role_tokens & resume_role_tokens)

    return {
        "has_section_structure": has_section_structure,
        "explicit_dump_present": explicit_dump_present,
        "has_substantive_experience": has_substantive_experience,
        "shared_role_tokens": shared_role_tokens,
        "role_title_alignment": len(shared_role_tokens),
    }


def _compound_term_pattern(term: str) -> re.Pattern[str]:
    """Boundary pattern refusing matches strictly inside hyphen/slash/ampersand compounds."""
    escaped = re.escape(term)
    left = r"(?<![A-Za-z0-9_.\-/&])" if term.startswith(".") else r"(?<![A-Za-z0-9_\-/&])"
    if term[-1] in "+#":
        right = r"(?![A-Za-z0-9_\-/&])"
    elif term.casefold() in {"c", "f", "j"}:
        right = r"(?![A-Za-z0-9_+#\-/&])"
    else:
        right = r"(?![A-Za-z0-9_\-/&])"
    return re.compile(rf"{left}{escaped}{right}", re.IGNORECASE)


def _is_span_covered(start: int, end: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(ks <= start and end <= ke for ks, ke in spans)


def _iter_list_items_with_spans(text: str, base_offset: int) -> List[Tuple[str, int, int]]:
    """Split a requirement-list clause on commas/coordinators while preserving exact offsets."""
    items: List[Tuple[str, int, int]] = []
    pos = 0
    for sep in re.finditer(r",|\s+\b(?:and|or)\b\s+", text):
        chunk = text[pos : sep.start()]
        items.append((chunk, base_offset + pos, base_offset + sep.start()))
        pos = sep.end()
    items.append((text[pos:], base_offset + pos, base_offset + len(text)))
    return items


def extract_jd_augmented_terms(
    jd_text: str,
    existing_skills: Sequence[str],
) -> List[str]:
    """Extract likely skill/tool terms missed by SkillTrie using general rules only.

    Purely orthographic + syntactic — NO hardcoded skill names or benchmark terms:
      - Rule A: internal mixed-case tokens (e.g. FastAPI, NetSuite, VaultMesh)
      - Rule B: symbol-bearing technical tokens (e.g. C++, C#, .NET, CI/CD, Node.js, FP&A)
      - Rule C: short uppercase acronyms / hyphenated codes (e.g. SQL, SOX, SOC-2, ISO-27001)
      - Rule D: items inside explicit JD requirement-list clauses

    Resolves compound/multi-word overlaps generically by character span so fragments
    of existing skills (e.g. ``REST``/``API`` inside ``REST API``, ``pgSQL`` inside
    ``PL/pgSQL``) or longer newly extracted compounds (e.g. ``SAP``/``QM`` inside
    ``SAP QM``, ``GD`` inside ``GD&T``, ``SOC`` inside ``SOC-2``) are suppressed
    unless they also occur standalone outside any longer span.
    """
    if not jd_text:
        return []
    existing_cf = {str(s).strip().casefold() for s in existing_skills if str(s).strip()}

    # Locate character spans already covered by existing_skills in jd_text.
    existing_spans: List[Tuple[int, int]] = []
    for s in existing_skills:
        clean_s = str(s).strip()
        if not clean_s:
            continue
        for m in _skill_boundary_pattern(clean_s).finditer(jd_text):
            existing_spans.append((m.start(), m.end()))

    raw_candidates: List[Tuple[str, int, int, int, int]] = []  # (clean, start, end, priority, subsumes_rank)

    def _clean_term(raw_val: str) -> str:
        raw_t = raw_val.strip(" ,;:!?()[]{}\"'`")
        if raw_t.lower() in _COMMON_DOT_SKILL_ALLOW:
            return raw_t.rstrip(".")
        return raw_t.strip(".")

    def _is_valid_term(clean: str) -> bool:
        if not clean or len(clean) < 2 or len(clean) > 40:
            return False
        cf = clean.casefold()
        if cf in existing_cf or cf in _GENERIC_LIST_FILLER or cf in _ROLE_STOPWORDS:
            return False
        if clean.isdigit():
            return False
        return True

    def _record(term: str, start: int, end: int, priority: int, subsumes_rank: int = 0) -> None:
        clean = _clean_term(term)
        if not _is_valid_term(clean):
            return
        # Trim outer stripped punctuation offsets so span reflects the cleaned token.
        lead_trim = term.find(clean)
        if lead_trim >= 0:
            s_adj = start + lead_trim
            e_adj = s_adj + len(clean)
        else:
            s_adj, e_adj = start, end
        raw_candidates.append((clean, s_adj, e_adj, priority, subsumes_rank))

    # Rule B: technical symbol/compound tokens (highest priority among new rules).
    for m in _SYMBOL_TECH_RE.finditer(jd_text):
        tok = m.group(1)
        low = tok.lower()
        if low in _PROSE_SLASH_PAIRS:
            continue
        if low.startswith(".") and low not in _COMMON_DOT_SKILL_ALLOW:
            continue
        if "/" in tok:
            left, right = tok.split("/", 1)
            if left.lower() in _GENERIC_LIST_FILLER and right.lower() in _GENERIC_LIST_FILLER:
                continue
            # Skip lowercase prose slash-pairs (e.g. "flux/variance") while preserving
            # uppercase/digit tech pairs (e.g. "CI/CD", "EMR/EHR", "PL/SQL") and short "ci/cd".
            if (
                tok.islower()
                and left.isalpha()
                and right.isalpha()
                and len(left) >= 4
                and len(right) >= 4
            ):
                continue
            # Also skip if both halves are already individually covered by existing skills.
            slash_pos = m.start(1) + len(left)
            if _is_span_covered(m.start(1), slash_pos, existing_spans) and _is_span_covered(
                slash_pos + 1, m.end(1), existing_spans
            ):
                continue
        _record(tok, m.start(1), m.end(1), priority=1)

    # Rule A: mixed-case / CamelCase tokens with at least one lower->UPPER transition.
    for m in _MIXED_CASE_TOKEN_RE.finditer(jd_text):
        tok = m.group(0)
        if re.search(r"[a-z][A-Z]", tok) and len(tok) >= 3:
            _record(tok, m.start(0), m.end(0), priority=2)

    # Rule C: uppercase acronyms & hyphenated alphanumeric codes (e.g. SOC-2, ISO-27001).
    for m in _ACRONYM_TOKEN_RE.finditer(jd_text):
        tok = m.group(1)
        if tok in _PROSE_ACRONYMS:
            continue
        if len(tok) < 2 or len(tok) > 14:
            continue
        if sum(1 for ch in tok if ch.isupper()) < 2:
            continue
        if (
            tok.lower() in _SECTION_HEADER_MAP
            or tok.lower() in _ROLE_STOPWORDS
            or tok.lower() in _GENERIC_LIST_FILLER
        ):
            continue
        _record(tok, m.start(1), m.end(1), priority=2)

    # Rule D: grammar-anchored explicit requirement-list clauses (preserving exact spans).
    for m in _JD_LIST_INTRO_RE.finditer(jd_text):
        list_body = m.group(1)
        base_off = m.start(1)
        for raw_chunk, c_start, c_end in _iter_list_items_with_spans(list_body, base_off):
            cleaned_raw = _clean_term(raw_chunk)
            cleaned = _LIST_LEADING_NOISE_RE.sub("", cleaned_raw).strip()
            cleaned = _LIST_TRAILING_NOISE_RE.sub("", cleaned).strip()
            cleaned = _LIST_LEADING_NOISE_RE.sub("", cleaned).strip()
            if not cleaned or len(cleaned) < 2 or len(cleaned) > 36:
                continue
            words = cleaned.split()
            if len(words) > 3:
                continue
            if all(w.lower().strip(".,;:") in (_GENERIC_LIST_FILLER | _ROLE_STOPWORDS) for w in words):
                continue
            if len(words) == 1:
                w = words[0]
                is_technical_shape = (
                    w[0].isupper()
                    or bool(re.search(r"[a-z][A-Z]", w))
                    or bool(re.search(r"[+#/.&]", w))
                    or (
                        w.islower()
                        and len(w) >= 3
                        and not _PURE_GERUND_OR_ADVERB_RE.match(w)
                        and w not in _GENERIC_LIST_FILLER
                        and w not in _ROLE_STOPWORDS
                    )
                )
                if not is_technical_shape:
                    continue
                if w.islower() and len(w) > 10:
                    continue
            else:
                if not any(
                    (w[0].isupper() or bool(re.search(r"[+#/.&]", w)) or w.lower() not in _GENERIC_LIST_FILLER)
                    for w in words
                ):
                    continue
            if re.match(r"^\d+\+?\s*(?:years?|yrs?|months?)$", cleaned, re.IGNORECASE):
                continue
            if len(words) >= 2 and re.match(r"^[a-z]+ing$", words[0]):
                continue
            idx_in_chunk = raw_chunk.find(cleaned)
            if idx_in_chunk >= 0:
                item_start = c_start + idx_in_chunk
                item_end = item_start + len(cleaned)
            else:
                item_start, item_end = c_start, c_end
            is_all_tech_or_cap = all(
                (w[0].isupper() or bool(re.search(r"[+#/.&]", w)) or bool(re.search(r"[a-z][A-Z]", w)))
                for w in words
            )
            _record(cleaned, item_start, item_end, priority=3, subsumes_rank=0 if is_all_tech_or_cap else 1)

    if not raw_candidates:
        return []

    # Group occurrences by casefolded term and resolve overlaps longest-span-first.
    # Rule A/B/C tokens and all-capitalized/technical Rule D phrases (rank 0) take
    # precedence over multi-word Rule D phrases containing plain lowercase prose (rank 1),
    # so "SAP QM" subsumes "SAP"+"QM" while "SOC-2" beats "SOC-2 audit readiness".
    by_cf: Dict[str, Dict[str, Any]] = {}
    for clean, start, end, prio, s_rank in raw_candidates:
        cf = clean.casefold()
        entry = by_cf.setdefault(
            cf,
            {
                "term": clean,
                "spans": [],
                "min_prio": prio,
                "min_rank": s_rank,
                "first_start": start,
                "max_len": end - start,
            },
        )
        if s_rank < entry["min_rank"]:
            entry["min_rank"] = s_rank
        if prio < entry["min_prio"]:
            entry["term"] = clean
            entry["min_prio"] = prio
        if start < entry["first_start"]:
            entry["first_start"] = start
        if (end - start) > entry["max_len"]:
            entry["max_len"] = end - start
        span = (start, end)
        if span not in entry["spans"]:
            entry["spans"].append(span)

    ordered = sorted(
        by_cf.values(),
        key=lambda e: (e["min_rank"], -e["max_len"], e["min_prio"], e["first_start"]),
    )
    kept_spans: List[Tuple[int, int]] = list(existing_spans)
    kept_entries: List[Dict[str, Any]] = []
    for entry in ordered:
        if entry["min_rank"] > 0:
            uncovered = [
                sp for sp in entry["spans"]
                if not any(sp[0] < ke and ks < sp[1] for ks, ke in kept_spans)
            ]
        else:
            uncovered = [sp for sp in entry["spans"] if not _is_span_covered(sp[0], sp[1], kept_spans)]
        if not uncovered:
            continue
        kept_entries.append(entry)
        kept_spans.extend(uncovered)

    kept_entries.sort(key=lambda e: e["first_start"])
    return [e["term"] for e in kept_entries]


def augment_skills_with_jd_terms(
    jd_text: str,
    base_jd_skills: Sequence[str],
    resume_text: str,
    base_resume_skills: Sequence[str],
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Augment JD & resume skill lists using general non-hardcoded JD-guided extraction.

    Returns ``(effective_jd_skills, effective_resume_skills, added_jd_terms, added_resume_matches)``.
    """
    added_jd = extract_jd_augmented_terms(jd_text, base_jd_skills)
    effective_jd = list(dict.fromkeys([*base_jd_skills, *added_jd]))
    if not added_jd or not resume_text:
        return effective_jd, list(base_resume_skills), added_jd, []

    base_res_cf = {s.strip().casefold() for s in base_resume_skills if s.strip()}
    added_resume: List[str] = []
    for term in added_jd:
        if term.casefold() in base_res_cf:
            continue
        if _compound_term_pattern(term).search(resume_text):
            added_resume.append(term)
            base_res_cf.add(term.casefold())
    effective_resume = list(base_resume_skills) + added_resume
    return effective_jd, effective_resume, added_jd, added_resume


@dataclass
class MitigationV2Audit:
    """Per-candidate transparency record for opt-in v2 mitigations."""

    name_line_stripped: bool = False
    contact_lines_stripped: int = 0
    inline_contacts_stripped: int = 0
    formatting_canonicalized: bool = False
    negated_skills_filtered: List[str] = field(default_factory=list)
    augmented_jd_skills: List[str] = field(default_factory=list)
    augmented_resume_matches: List[str] = field(default_factory=list)
    matched_jd_skills_total: int = 0
    demonstrated_jd_skills: List[str] = field(default_factory=list)
    structured_preserved_jd_skills: List[str] = field(default_factory=list)
    uncorroborated_jd_skills: List[str] = field(default_factory=list)
    evidence_tier: str = "baseline"
    evidence_factor: float = 1.0
    explicit_keyword_dump_detected: bool = False
    has_substantive_experience: bool = False
    role_title_alignment: int = 0
    shared_role_tokens: List[str] = field(default_factory=list)
    raw_skill_overlap: float = 0.0
    adjusted_skill_overlap: float = 0.0
    raw_skill_coverage: Optional[float] = None
    adjusted_skill_coverage: Optional[float] = None
    raw_keyword_overlap: float = 0.0
    adjusted_keyword_overlap: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _find_line_info(sections: Sequence[Mapping[str, Any]], offset: int) -> Mapping[str, Any]:
    for info in sections:
        if int(info["start"]) <= offset <= int(info["end"]):
            return info
    return sections[-1] if sections else {"start": 0, "end": 0, "text": "", "section": "header", "is_header_only": False, "is_inline_header": False}


def classify_and_filter_skills_v2(
    resume_text: str,
    resume_skills: Sequence[str],
    job_description: str,
    job_skills: Sequence[str],
    extractor: Any,
    cfg: CandidateMitigationV2Config,
) -> Tuple[List[str], Dict[str, Any]]:
    """Section-aware, domain-agnostic skill negation filter + 3-tier corroboration."""
    sections = parse_resume_sections(resume_text)
    struct = _analyze_resume_structure(resume_text, sections, job_description)

    info: Dict[str, Any] = {
        "negated_skills_filtered": [],
        "demonstrated_jd_skills": [],
        "structured_preserved_jd_skills": [],
        "uncorroborated_jd_skills": [],
        "evidence_tier": "baseline",
        "evidence_factor": 1.0,
        "explicit_keyword_dump_detected": bool(struct["explicit_dump_present"]),
        "has_substantive_experience": bool(struct["has_substantive_experience"]),
        "role_title_alignment": int(struct["role_title_alignment"]),
        "shared_role_tokens": list(struct["shared_role_tokens"]),
    }

    need_ctx = (
        cfg.filter_negated_skills
        or cfg.enable_domain_agnostic_corroboration
        or cfg.preserve_terse_structured
    )
    if not need_ctx:
        return list(resume_skills), info

    all_lookup_skills = list(dict.fromkeys([*resume_skills, *job_skills]))
    raw_spans = _safe_extract_spans(extractor, resume_text, all_lookup_skills)

    # Collect span contexts per skill (casefolded).
    contexts_by_skill: Dict[str, List[str]] = {}
    for span in raw_spans:
        key = str(span.get("skill", "")).strip().casefold()
        if not key:
            continue
        s_start, s_end = int(span["start"]), int(span["end"])
        line_info = _find_line_info(sections, s_start)
        ctx = _classify_span_v2(
            resume_text,
            s_start,
            s_end,
            line_info,
            has_section_structure=bool(struct["has_section_structure"]),
        )
        contexts_by_skill.setdefault(key, []).append(ctx)

    # Fallback regex spans for any extracted/augmented skill missing from SkillTrie.extract_skill_spans.
    missing_from_spans = [s for s in resume_skills if s.strip().casefold() not in contexts_by_skill]
    if missing_from_spans:
        for span in _find_fallback_skill_spans(resume_text, missing_from_spans):
            key = str(span.get("skill", "")).strip().casefold()
            if not key:
                continue
            s_start, s_end = int(span["start"]), int(span["end"])
            line_info = _find_line_info(sections, s_start)
            ctx = _classify_span_v2(
                resume_text,
                s_start,
                s_end,
                line_info,
                has_section_structure=bool(struct["has_section_structure"]),
            )
            contexts_by_skill.setdefault(key, []).append(ctx)

    # 1. Negation filtering: drop ONLY skills where EVERY occurrence is negated.
    negated_keys: Set[str] = set()
    negated_names: List[str] = []
    if cfg.filter_negated_skills:
        for skill in resume_skills:
            key = skill.strip().casefold()
            ctxs = contexts_by_skill.get(key, [])
            if ctxs and all(c == "negated" for c in ctxs):
                if key not in negated_keys:
                    negated_keys.add(key)
                    negated_names.append(skill)
        filtered = [s for s in resume_skills if s.strip().casefold() not in negated_keys]
    else:
        filtered = list(resume_skills)
    info["negated_skills_filtered"] = negated_names

    # 2. Domain-agnostic 3-tier corroboration.
    jd_map: Dict[str, str] = {}
    for s in job_skills:
        clean = str(s).strip()
        if clean:
            jd_map.setdefault(clean.casefold(), clean)
    found_keys = skill_set(filtered)
    matched_jd_keys = [k for k in jd_map if k in found_keys]

    if not cfg.enable_domain_agnostic_corroboration:
        info["demonstrated_jd_skills"] = [jd_map[k] for k in matched_jd_keys]
        info["evidence_tier"] = "unweighted"
        info["evidence_factor"] = 1.0
        return filtered, info

    demo_names: List[str] = []
    list_only_names: List[Tuple[str, bool]] = []  # (display_name, has_explicit_dump_occ)
    for key in matched_jd_keys:
        ctxs = [c for c in contexts_by_skill.get(key, []) if c != "negated"]
        if any(c == "demonstrated" for c in ctxs):
            demo_names.append(jd_map[key])
        else:
            only_dump = bool(ctxs) and all(c == "keyword_dump" for c in ctxs)
            list_only_names.append((jd_map[key], only_dump))

    preserved_names: List[str] = []
    uncorr_names: List[str] = []

    has_demo = len(demo_names) > 0
    explicit_dump = bool(struct["explicit_dump_present"])
    has_sub_exp = bool(struct["has_substantive_experience"])
    role_aligned = int(struct["role_title_alignment"]) >= 1

    for name, only_dump in list_only_names:
        if not cfg.preserve_terse_structured:
            uncorr_names.append(name)
            continue
        if only_dump:
            uncorr_names.append(name)
            continue
        # Conservatively preserve structured skill-list items when:
        #   - no explicit keyword dump header is present AND
        #   - either the candidate already demonstrates >=1 JD skill in Experience/Projects,
        #     OR the resume has no substantive unrelated Experience narrative,
        #     OR role titles align with the JD role domain.
        if explicit_dump and not has_demo:
            uncorr_names.append(name)
        elif has_demo or (not has_sub_exp) or role_aligned:
            preserved_names.append(name)
        else:
            uncorr_names.append(name)

    info["demonstrated_jd_skills"] = demo_names
    info["structured_preserved_jd_skills"] = preserved_names
    info["uncorroborated_jd_skills"] = uncorr_names

    if matched_jd_keys:
        w_sum = (
            1.0 * len(demo_names)
            + cfg.terse_preserved_weight * len(preserved_names)
            + cfg.uncorroborated_mention_weight * len(uncorr_names)
        )
        info["evidence_factor"] = w_sum / len(matched_jd_keys)
        if len(uncorr_names) == len(matched_jd_keys):
            info["evidence_tier"] = "uncorroborated_dump"
        elif len(demo_names) == len(matched_jd_keys):
            info["evidence_tier"] = "demonstrated"
        elif len(demo_names) == 0 and len(preserved_names) > 0 and len(uncorr_names) == 0:
            info["evidence_tier"] = "structured_preserved"
        else:
            info["evidence_tier"] = "mixed"
    else:
        info["evidence_tier"] = "no_jd_skill_match"
        info["evidence_factor"] = 1.0

    return filtered, info


def compute_candidate_features_v2(
    resume_text: str,
    resume_skills: Sequence[str],
    job_description: str,
    job_skills: Sequence[str],
    extractor: Any,
    cfg: CandidateMitigationV2Config,
    preprocess_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Features, MitigationV2Audit]:
    """Compute shared ``pipeline.scoring.Features`` with opt-in v2 mitigations."""
    base_job_features = JobFeatures(job_description, job_skills)
    raw_features = base_job_features.compare(resume_text, resume_skills)

    audit = MitigationV2Audit(
        name_line_stripped=bool((preprocess_meta or {}).get("name_line_stripped", False)),
        contact_lines_stripped=int((preprocess_meta or {}).get("contact_lines_stripped", 0)),
        inline_contacts_stripped=int((preprocess_meta or {}).get("inline_contacts_stripped", 0)),
        formatting_canonicalized=bool((preprocess_meta or {}).get("formatting_canonicalized", False)),
        raw_skill_overlap=raw_features.skill_overlap,
        raw_skill_coverage=raw_features.skill_coverage,
        raw_keyword_overlap=raw_features.keyword_overlap,
    )

    if cfg.is_baseline():
        audit.adjusted_skill_overlap = raw_features.skill_overlap
        audit.adjusted_skill_coverage = raw_features.skill_coverage
        audit.adjusted_keyword_overlap = raw_features.keyword_overlap
        return raw_features, audit

    # Optional general JD-guided extraction augmentation.
    if cfg.enable_jd_guided_extraction:
        eff_jd_skills, eff_res_skills, added_jd, added_res = augment_skills_with_jd_terms(
            jd_text=job_description,
            base_jd_skills=job_skills,
            resume_text=resume_text,
            base_resume_skills=resume_skills,
        )
        eff_job_features = JobFeatures(job_description, eff_jd_skills)
    else:
        eff_jd_skills = list(job_skills)
        eff_res_skills = list(resume_skills)
        added_jd = []
        added_res = []
        eff_job_features = base_job_features

    filtered_skills, info = classify_and_filter_skills_v2(
        resume_text=resume_text,
        resume_skills=eff_res_skills,
        job_description=job_description,
        job_skills=eff_jd_skills,
        extractor=extractor,
        cfg=cfg,
    )

    kw_text = resume_text
    if cfg.filter_negated_skills and cfg.exclude_negated_skill_keywords and info["negated_skills_filtered"]:
        kw_text = _strip_negated_skill_tokens(resume_text, info["negated_skills_filtered"])

    filtered_features = eff_job_features.compare(kw_text, filtered_skills)
    factor = float(info["evidence_factor"])

    adj_skill_overlap = filtered_features.skill_overlap * factor
    adj_skill_cov = (
        filtered_features.skill_coverage * factor
        if filtered_features.skill_coverage is not None
        else None
    )
    adj_kw_overlap = filtered_features.keyword_overlap
    # Dampen keyword Jaccard ONLY when uncorroborated/dump evidence dominates (zero demonstrated
    # AND zero structured-preserved skills), preserving terse qualified resumes.
    if (
        cfg.enable_domain_agnostic_corroboration
        and len(info["uncorroborated_jd_skills"]) > 0
        and len(info["demonstrated_jd_skills"]) == 0
        and len(info["structured_preserved_jd_skills"]) == 0
    ):
        adj_kw_overlap = filtered_features.keyword_overlap * factor

    final_features = Features(
        skill_overlap=adj_skill_overlap,
        keyword_overlap=adj_kw_overlap,
        skill_coverage=adj_skill_cov,
        matched_skills=filtered_features.matched_skills,
        unmatched_skills=filtered_features.unmatched_skills,
    )

    audit.negated_skills_filtered = list(info["negated_skills_filtered"])
    audit.augmented_jd_skills = added_jd
    audit.augmented_resume_matches = added_res
    audit.matched_jd_skills_total = len(filtered_features.matched_skills)
    audit.demonstrated_jd_skills = list(info["demonstrated_jd_skills"])
    audit.structured_preserved_jd_skills = list(info["structured_preserved_jd_skills"])
    audit.uncorroborated_jd_skills = list(info["uncorroborated_jd_skills"])
    audit.evidence_tier = str(info["evidence_tier"])
    audit.evidence_factor = factor
    audit.explicit_keyword_dump_detected = bool(info["explicit_keyword_dump_detected"])
    audit.has_substantive_experience = bool(info["has_substantive_experience"])
    audit.role_title_alignment = int(info["role_title_alignment"])
    audit.shared_role_tokens = list(info["shared_role_tokens"])
    audit.adjusted_skill_overlap = adj_skill_overlap
    audit.adjusted_skill_coverage = adj_skill_cov
    audit.adjusted_keyword_overlap = adj_kw_overlap
    return final_features, audit


def rank_with_mitigation_v2(
    pipeline: TriadRankPipeline,
    job_description: str,
    job_category: str,
    candidates: Sequence[Mapping[str, Any]],
    top_k: Optional[int] = None,
    cfg: Optional[CandidateMitigationV2Config] = None,
    cache: Optional[NeuralOutputCache] = None,
) -> Tuple[List[CandidateResult], Dict[str, MitigationV2Audit], Dict[str, float]]:
    """Run TriadRank's trained offline models with an opt-in v2 config (non-invasive)."""
    active_cfg = cfg or v2_baseline_config()
    limit = pipeline.top_k if top_k is None else top_k
    if limit < 0:
        raise ValueError("top_k must be nonnegative")
    if not candidates or limit == 0:
        return [], {}, {"tier3_ms": 0.0, "tier2_ms": 0.0, "tier1_ms": 0.0, "total_ms": 0.0}

    norm_cat = validate_category(job_category)
    target_cat_id = pipeline.name_to_id.get(norm_cat)
    if target_cat_id is None:
        raise ValueError(f"Unknown job category: {job_category}")

    t_all = time.perf_counter()

    # Tier 3
    t3 = time.perf_counter()
    job_skills = pipeline.extractor.extract_skills_list(job_description) if pipeline.tier3_use_skill_overlap else []

    tier3_rows: List[Dict[str, Any]] = []
    audits: Dict[str, MitigationV2Audit] = {}

    for cand in candidates:
        cid = str(cand.get("id", "unknown"))
        raw_text = str(cand.get("text", ""))
        proc_text, prep_meta = preprocess_resume_text_v2(raw_text, active_cfg)

        if pipeline.tier3_use_skill_overlap:
            if cache is not None and proc_text in cache.extraction:
                extraction, resume_skills = cache.extraction[proc_text]
            else:
                extraction = pipeline.extractor.extract(proc_text)
                resume_skills = merge_extracted_skills(extraction)
                if cache is not None:
                    cache.extraction[proc_text] = (extraction, resume_skills)
        else:
            extraction, resume_skills = {}, []

        features, audit = compute_candidate_features_v2(
            resume_text=proc_text,
            resume_skills=resume_skills,
            job_description=job_description,
            job_skills=job_skills,
            extractor=pipeline.extractor,
            cfg=active_cfg,
            preprocess_meta=prep_meta,
        )
        audits[cid] = audit
        tier3_rows.append({
            "id": cid,
            "text": proc_text,
            "skills": list(resume_skills),
            "extraction": extraction,
            "features": features,
            "keyword_overlap": features.keyword_overlap,
            "skill_overlap": features.skill_overlap,
            "combined_score": pipeline.policy.retrieval_score(features, pipeline.scoring_mode),
        })

    tier3_rows.sort(key=lambda x: x["combined_score"], reverse=True)
    shortlisted = tier3_rows[: pipeline.retrieval_k]
    tier3_ms = (time.perf_counter() - t3) * 1000.0

    # Tier 2: CategoryEncoder
    t2 = time.perf_counter()
    t2_misses: List[Dict[str, Any]] = []
    for row in shortlisted:
        key = (norm_cat, row["text"])
        if cache is not None and key in cache.tier2:
            row["category"] = dict(cache.tier2[key])
        else:
            t2_misses.append(row)

    if t2_misses:
        batch_size = max(1, int(config["inference"].get("batch_size", 32)))
        max_len = config["models"]["category_encoder"].get("max_seq_length", 256)
        for start in range(0, len(t2_misses), batch_size):
            chunk = t2_misses[start : start + batch_size]
            cleaned = [clean_resume_text(c["text"]) for c in chunk]
            enc = pipeline._cat_tokenizer(
                cleaned,
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                preds = pipeline.model2.predict(
                    enc["input_ids"].to(pipeline.device),
                    enc["attention_mask"].to(pipeline.device),
                )
            for idx, row in enumerate(chunk):
                pred_id = preds["predicted_class"][idx].item()
                conf = preds["confidence"][idx].item()
                pred_name = pipeline.id_to_name[pred_id]
                is_match = pred_id == target_cat_id
                factor = (
                    1.0
                    if is_match
                    else pipeline._get_category_penalty(pred_name, pipeline.id_to_name.get(target_cat_id, ""))
                )
                probs = preds["probabilities"][idx]
                cat_obj = {
                    "predicted_id": pred_id,
                    "predicted_name": pred_name,
                    "target_id": target_cat_id,
                    "is_match": is_match,
                    "confidence": conf,
                    "penalty_factor": factor,
                    "probabilities": {
                        pipeline.id_to_name[i]: float(probs[i])
                        for i in range(probs.shape[0])
                    },
                }
                row["category"] = cat_obj
                if cache is not None:
                    cache.tier2[(norm_cat, row["text"])] = dict(cat_obj)
    tier2_ms = (time.perf_counter() - t2) * 1000.0

    # Tier 1: CrossEncoder
    t1 = time.perf_counter()
    t1_misses: List[Dict[str, Any]] = []
    label_map = {0: "Bad Fit", 1: "Potential Fit", 2: "Good Fit"}
    for row in shortlisted:
        key = (job_description, row["text"])
        if cache is not None and key in cache.tier1:
            row["_t1_raw"] = dict(cache.tier1[key])
        else:
            t1_misses.append(row)

    if t1_misses:
        max_len = config["models"]["cross_encoder"].get("max_seq_length", 512)
        batch_size = max(1, int(config.get("inference", {}).get("batch_size", 32) or 32))
        for start in range(0, len(t1_misses), batch_size):
            chunk = t1_misses[start : start + batch_size]
            batch = load_inference_batch(
                resumes=[c["text"] for c in chunk],
                job_description=job_description,
                tokenizer_name=config["models"]["cross_encoder"]["pretrained_model"],
                max_seq_length=max_len,
                tokenizer=pipeline._cross_tokenizer,
            )
            input_ids = batch["input_ids"].to(pipeline.device)
            attention_mask = batch["attention_mask"].to(pipeline.device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(pipeline.device)
            with torch.no_grad():
                preds = pipeline.model1.predict(input_ids, attention_mask, token_type_ids=token_type_ids)
            for idx, row in enumerate(chunk):
                raw_score = preds["score"][idx].item()
                pred_cls = preds["predicted_class"][idx].item()
                probs = preds["probabilities"][idx].cpu().numpy()
                t1_obj = {
                    "raw_score": float(raw_score),
                    "predicted_class": int(pred_cls),
                    "label": label_map[pred_cls],
                    "label_probabilities": {
                        label_map[i]: float(probs[i]) for i in range(len(probs))
                    },
                    "confidence": float(probs[pred_cls]),
                }
                row["_t1_raw"] = t1_obj
                if cache is not None:
                    cache.tier1[(job_description, row["text"])] = dict(t1_obj)

    results: List[CandidateResult] = []
    for row in shortlisted:
        t1_obj = row["_t1_raw"]
        cat_obj = row["category"]
        extraction = row.get("extraction", {})
        breakdown = pipeline.policy.explain(
            row["features"],
            cat_obj["penalty_factor"],
            t1_obj["raw_score"],
            pipeline.scoring_mode,
        )
        results.append(
            CandidateResult(
                candidate_id=row["id"],
                final_score=breakdown.total,
                raw_score=t1_obj["raw_score"],
                label=t1_obj["label"],
                label_probabilities=dict(t1_obj["label_probabilities"]),
                category_match=cat_obj["is_match"],
                category_predicted=cat_obj["predicted_name"],
                category_confidence=cat_obj["confidence"],
                skill_overlap=row["skill_overlap"],
                keyword_overlap=row["keyword_overlap"],
                ner_skills=row["skills"],
                features=row["features"],
                score_breakdown=breakdown,
                experience_years=extraction.get("experience_years", 0) or 0,
                education=extraction.get("education", []) or [],
                processing_time=0.0,
                metadata={
                    "penalty_factor": cat_obj["penalty_factor"],
                    "experience_years": extraction.get("experience_years", 0),
                    "mitigation_config": active_cfg.name,
                    "evidence_tier": audits[row["id"]].evidence_tier,
                    "evidence_factor": audits[row["id"]].evidence_factor,
                    "negated_skills_filtered": list(audits[row["id"]].negated_skills_filtered),
                    "augmented_resume_matches": list(audits[row["id"]].augmented_resume_matches),
                    "explicit_keyword_dump_detected": audits[row["id"]].explicit_keyword_dump_detected,
                },
            )
        )

    results.sort(key=lambda x: x.final_score, reverse=True)
    results = results[:limit]
    total_ms = (time.perf_counter() - t_all) * 1000.0
    for r in results:
        r.processing_time = total_ms / 1000.0
    tier1_ms = (time.perf_counter() - t1) * 1000.0
    return results, audits, {
        "tier3_ms": tier3_ms,
        "tier2_ms": tier2_ms,
        "tier1_ms": tier1_ms,
        "total_ms": total_ms,
    }
