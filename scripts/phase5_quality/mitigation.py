"""Opt-in candidate mitigation pipeline for Phase 5 quality remediation.

All mitigations are OFF by default (``baseline_config()``) and must be opted
into explicitly (e.g. ``candidate_v1_config()``). No live defaults, config
files, model weights, or historical Phase 1-4 scoring paths are modified.

Design principle — NO tuning on test data:
  Every rule and constant below is fixed *a priori* from structural text
  properties and Phase 3's existing clause/context taxonomy
  (``pipeline.evidence._classify_context``). No grid search, threshold fitting,
  or benchmark-specific name/keyword lists are used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import time
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from config import config
from data.loaders import clean_resume_text, load_inference_batch, validate_category
from models.extractor import merge_extracted_skills
from pipeline.evidence import _classify_context, _find_fallback_skill_spans, _safe_extract_spans
from pipeline.inference import CandidateResult, TriadRankPipeline
from pipeline.scoring import Features, JobFeatures, jaccard, keywords, skill_set


# Fixed a priori constants (NOT tuned on synthetic_benchmark.json or test CSVs).
DEFAULT_UNCORROBORATED_MENTION_WEIGHT = 0.25

# Structural identity/header detection (no benchmark-specific name lists).
_LABELED_NAME_LINE_RE = re.compile(r"^\s*(?:full\s+)?name\s*[:\-]\s*(.+?)\s*$", re.IGNORECASE)
_LABELED_CONTACT_LINE_RE = re.compile(
    r"^\s*(?:email|e-mail|phone|tel|telephone|mobile|cell|fax|address|location|linkedin|github|portfolio|website)\s*[:\-]\s*.+$",
    re.IGNORECASE,
)
_INLINE_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_INLINE_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|\b(?:linkedin|github)\.com/\S+)", re.IGNORECASE)
_YEAR_RANGE_RE = r"\b(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}\b"
_LABELED_PHONE_INLINE_RE = re.compile(
    r"(?i)\b(?:phone|tel|telephone|mobile|cell)\s*[:#][ \t]*[\+(]?\d[\d \t().\-]{5,}\d"
)
_RAW_PHONE_INLINE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?|\d{2,4}[\s.\-])\d{3,4}[\s.\-]\d{3,4}(?!\d)"
)
_PHONE_OR_YEAR_RE = re.compile(f"({_YEAR_RANGE_RE})|({_RAW_PHONE_INLINE_RE.pattern})")
_INLINE_CONTACT_LABEL_RE = re.compile(
    r"(?i)\b(?:email|e-mail|phone|tel|telephone|mobile|cell|linkedin|github)\s*[:#][ \t]*(?=\S)"
)
_NAME_TOKEN_RE = re.compile(r"^[A-Za-z](?:[A-Za-z'\u2019\-]*[A-Za-z]|\.)?$")
_NON_NAME_WORDS = frozenset({
    "summary", "objective", "skills", "experience", "education",
    "certifications", "certification", "license", "licenses", "profile",
    "work", "employment", "history", "professional", "technical", "core",
    "qualifications", "projects", "references", "contact", "email", "phone",
    "tel", "telephone", "mobile", "cell", "address", "resume", "curriculum",
    "vitae", "cv", "senior", "junior", "lead", "staff", "principal",
    "manager", "director", "engineer", "developer", "analyst", "accountant",
    "coordinator", "specialist", "generalist", "architect", "administrator",
    "admin", "assistant", "associate", "consultant", "designer", "technician",
    "nurse", "therapist", "officer", "clerk", "intern", "representative",
    "executive", "scientist", "researcher", "built", "led", "managed",
    "developed", "with", "for", "and", "the", "years", "year", "of", "in", "to",
    "seeking", "motivated", "experienced", "applying", "target", "role",
    "keywords", "overview", "highlights", "awards", "publications", "volunteer",
})

# Canonical formatting tables.
_DASH_TRANSLATION = str.maketrans({
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
})
_LEADING_BULLET_RE = re.compile(r"^[\-\*\+\u2022\u2023\u25e6\u2043\u2219\u25aa\u25cf\u25a0]\s+")
_INLINE_BULLET_SEP_RE = re.compile(r"[ \t]+[\u2022\u2023\u25e6\u2043\u2219\u25aa\u25cf\u25a0][ \t]+")
_CANONICAL_HEADERS: Dict[str, str] = {
    "summary": "Summary",
    "professional summary": "Professional Summary",
    "objective": "Objective",
    "profile": "Profile",
    "skills": "Skills",
    "technical skills": "Technical Skills",
    "core competencies": "Core Competencies",
    "technologies": "Technologies",
    "keywords": "Keywords",
    "experience": "Experience",
    "work experience": "Work Experience",
    "employment history": "Employment History",
    "projects": "Projects",
    "education": "Education",
    "certifications": "Certifications",
    "certification": "Certification",
    "licenses": "Licenses",
    "license": "License",
    "qualifications": "Qualifications",
    "references": "References",
    "contact": "Contact",
}
_HEADER_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z ]{1,30}):(.*)$")
_EXPLICIT_KEYWORD_DUMP_RE = re.compile(
    r"(?im)\b(?:keywords|target\s+role\s+keywords|ats\s+keywords)\s*[:\-]\s*[^\n]+"
)
_PIPE_SEP_CLEAN_RE = re.compile(r"(?:\s*\|\s*){2,}")


@dataclass(frozen=True)
class CandidateMitigationConfig:
    """Opt-in feature flags for Phase 5 candidate quality mitigations.

    All flags default to ``False`` (exact baseline behavior).
    """

    name: str = "baseline"
    strip_identity_header: bool = False
    canonicalize_formatting: bool = False
    filter_negated_skills: bool = False
    dampen_keyword_stuffing: bool = False
    uncorroborated_mention_weight: float = DEFAULT_UNCORROBORATED_MENTION_WEIGHT
    exclude_negated_skill_keywords: bool = True

    def __post_init__(self) -> None:
        w = float(self.uncorroborated_mention_weight)
        if not (0.0 <= w <= 1.0):
            raise ValueError(f"uncorroborated_mention_weight must lie in [0, 1], got {w}")

    def is_baseline(self) -> bool:
        return not (
            self.strip_identity_header
            or self.canonicalize_formatting
            or self.filter_negated_skills
            or self.dampen_keyword_stuffing
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def baseline_config() -> CandidateMitigationConfig:
    return CandidateMitigationConfig(name="baseline")


def candidate_v1_config() -> CandidateMitigationConfig:
    """Principled opt-in candidate combining all 4 mitigations (fixed a priori constants)."""
    return CandidateMitigationConfig(
        name="candidate_v1",
        strip_identity_header=True,
        canonicalize_formatting=True,
        filter_negated_skills=True,
        dampen_keyword_stuffing=True,
        uncorroborated_mention_weight=DEFAULT_UNCORROBORATED_MENTION_WEIGHT,
        exclude_negated_skill_keywords=True,
    )


def _is_standalone_name_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 60:
        return False
    if any(ch in stripped for ch in (":", ";", ",", "|", "@", "/", "\\", "?", "!")):
        return False
    if any(ch.isdigit() for ch in stripped):
        return False
    if stripped.startswith(("-", "*", "\u2022", "+")):
        return False
    tokens = stripped.split()
    if not (2 <= len(tokens) <= 4):
        return False
    for tok in tokens:
        if not _NAME_TOKEN_RE.match(tok):
            return False
        norm = tok.strip(".'\u2019-").lower()
        if norm in _NON_NAME_WORDS:
            return False
    return True


def strip_identity_and_contacts(text: str) -> Tuple[str, Dict[str, Any]]:
    """Remove structural top-of-resume name lines and explicit contact fields.

    Uses only structural checks (no benchmark-specific name lists) and preserves
    spaced year ranges such as ``2018 - 2022``.
    """
    if not text:
        return "", {"name_line_stripped": False, "contact_lines_stripped": 0, "inline_contacts_stripped": 0}

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    kept: List[str] = []
    name_stripped = False
    contact_lines_stripped = 0
    inline_stripped = 0
    checked_header_name = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue

        # Check top non-empty line for standalone or labeled candidate name.
        if not checked_header_name:
            checked_header_name = True
            labeled_name = _LABELED_NAME_LINE_RE.match(stripped)
            if labeled_name and _is_standalone_name_line(labeled_name.group(1)):
                name_stripped = True
                continue
            if _is_standalone_name_line(stripped):
                name_stripped = True
                continue

        # Drop full standalone labeled contact lines (only when the entire line is contact info).
        if _LABELED_CONTACT_LINE_RE.match(stripped) and not re.search(
            r"\b(?:Summary|Skills|Experience|Education|Certifications|License)\s*:",
            stripped,
            re.IGNORECASE,
        ):
            contact_lines_stripped += 1
            continue

        # Strip inline email, URL, and phone segments while preserving year ranges.
        updated = line
        # Handle pipe-separated contact segments (e.g. "Email: a@b.com | Phone: +1-555-0101").
        if "|" in updated and (
            _INLINE_EMAIL_RE.search(updated)
            or _LABELED_PHONE_INLINE_RE.search(updated)
            or _INLINE_URL_RE.search(updated)
        ):
            parts = [p.strip() for p in updated.split("|")]
            kept_parts: List[str] = []
            for part in parts:
                if _LABELED_CONTACT_LINE_RE.match(part):
                    inline_stripped += 1
                    continue
                if _INLINE_EMAIL_RE.fullmatch(part) or _INLINE_URL_RE.fullmatch(part):
                    inline_stripped += 1
                    continue
                kept_parts.append(part)
            updated = " | ".join(kept_parts)
            if not updated.strip():
                contact_lines_stripped += 1
                continue

        def _count_sub(pattern: re.Pattern[str], value: str) -> str:
            nonlocal inline_stripped
            new_val, n = pattern.subn(" ", value)
            inline_stripped += n
            return new_val

        updated = _count_sub(_INLINE_EMAIL_RE, updated)
        updated = _count_sub(_INLINE_URL_RE, updated)
        updated = _count_sub(_LABELED_PHONE_INLINE_RE, updated)

        def _sub_phone_or_year(match: re.Match[str]) -> str:
            nonlocal inline_stripped
            if match.group(1) is not None:
                return match.group(1)
            inline_stripped += 1
            return " "

        updated = _PHONE_OR_YEAR_RE.sub(_sub_phone_or_year, updated)
        updated = _INLINE_CONTACT_LABEL_RE.sub(" ", updated)
        updated = _PIPE_SEP_CLEAN_RE.sub(" | ", updated)
        updated = re.sub(r"[ \t]{2,}", " ", updated).strip()
        updated = updated.strip("| ").strip()
        if not updated:
            continue
        kept.append(updated)

    result = "\n".join(kept)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result, {
        "name_line_stripped": name_stripped,
        "contact_lines_stripped": contact_lines_stripped,
        "inline_contacts_stripped": inline_stripped,
    }


def canonicalize_resume_formatting(text: str) -> str:
    """Canonicalize Unicode, punctuation, bullets, headers, and whitespace.

    Preserves line boundaries (needed by clause/negation rules) and technical
    skill tokens such as ``C++``, ``C#``, ``.NET``, ``Node.js``, and ``CI/CD``.
    """
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    norm = norm.replace("\r\n", "\n").replace("\r", "\n")
    norm = norm.translate(_DASH_TRANSLATION)

    out_lines: List[str] = []
    for raw_line in norm.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        # Normalize inline bullet separators ("A • B" -> "A | B") before leading bullets.
        line = _INLINE_BULLET_SEP_RE.sub(" | ", line)
        # Normalize leading bullet markers to "- ".
        line = _LEADING_BULLET_RE.sub("- ", line)
        # Normalize canonical section header casing ("SKILLS:" -> "Skills:").
        hm = _HEADER_PREFIX_RE.match(line)
        if hm:
            hdr_key = hm.group(1).strip().lower()
            if hdr_key in _CANONICAL_HEADERS:
                rest = hm.group(2).strip()
                canon_hdr = _CANONICAL_HEADERS[hdr_key]
                line = f"{canon_hdr}: {rest}" if rest else f"{canon_hdr}:"
        out_lines.append(line)

    return "\n".join(out_lines)


def preprocess_resume_text(
    text: str,
    cfg: CandidateMitigationConfig,
) -> Tuple[str, Dict[str, Any]]:
    """Apply configured text-level mitigations deterministically without mutating input."""
    current = text or ""
    meta: Dict[str, Any] = {
        "name_line_stripped": False,
        "contact_lines_stripped": 0,
        "inline_contacts_stripped": 0,
        "formatting_canonicalized": False,
    }
    if cfg.canonicalize_formatting:
        # Canonicalize BEFORE identity stripping so smart quotes/bullets/NBSP normalize cleanly.
        current = canonicalize_resume_formatting(current)
        meta["formatting_canonicalized"] = True
    if cfg.strip_identity_header:
        current, id_meta = strip_identity_and_contacts(current)
        meta.update(id_meta)
    if cfg.canonicalize_formatting:
        # Re-trim blank lines introduced by stripping a top header/contact line.
        current = canonicalize_resume_formatting(current)
    return current, meta


@dataclass
class MitigationAudit:
    """Per-candidate transparency record of what an opt-in mitigation changed."""

    name_line_stripped: bool = False
    contact_lines_stripped: int = 0
    inline_contacts_stripped: int = 0
    formatting_canonicalized: bool = False
    negated_skills_filtered: List[str] = field(default_factory=list)
    matched_jd_skills_total: int = 0
    demonstrated_jd_skills: List[str] = field(default_factory=list)
    mentioned_only_jd_skills: List[str] = field(default_factory=list)
    evidence_factor: float = 1.0
    explicit_keyword_dump_detected: bool = False
    raw_skill_overlap: float = 0.0
    adjusted_skill_overlap: float = 0.0
    raw_skill_coverage: Optional[float] = None
    adjusted_skill_coverage: Optional[float] = None
    raw_keyword_overlap: float = 0.0
    adjusted_keyword_overlap: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _strip_negated_skill_tokens(text: str, negated_skills: Sequence[str]) -> str:
    """Remove canonical/surface tokens of purely negated skills from keyword text only."""
    if not negated_skills:
        return text
    updated = text
    for skill in negated_skills:
        s = skill.strip()
        if not s:
            continue
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])", re.IGNORECASE)
        updated = pat.sub(" ", updated)
    return updated


def classify_and_filter_skills(
    resume_text: str,
    resume_skills: Sequence[str],
    job_skills: Sequence[str],
    extractor: Any,
    cfg: CandidateMitigationConfig,
) -> Tuple[List[str], Dict[str, Any]]:
    """Classify skill mentions via Phase 3's ``_classify_context`` (read-only).

    - When ``filter_negated_skills`` is True, removes skills where EVERY
      detected occurrence is classified as ``negated`` (mixed negated+affirmed
      skills are conservatively retained).
    - When ``dampen_keyword_stuffing`` is True, computes a fixed *a priori*
      ``evidence_factor`` weighting demonstrated JD skills at 1.0 and bare
      mentioned-only JD skills at ``cfg.uncorroborated_mention_weight``.
    """
    info: Dict[str, Any] = {
        "negated_skills_filtered": [],
        "demonstrated_jd_skills": [],
        "mentioned_only_jd_skills": [],
        "matched_jd_skills_total": 0,
        "evidence_factor": 1.0,
        "explicit_keyword_dump_detected": bool(_EXPLICIT_KEYWORD_DUMP_RE.search(resume_text or "")),
    }
    if not (cfg.filter_negated_skills or cfg.dampen_keyword_stuffing):
        return list(resume_skills), info

    all_lookup_skills = list(dict.fromkeys([*resume_skills, *job_skills]))
    raw_spans = _safe_extract_spans(extractor, resume_text, all_lookup_skills)

    # Group spans by casefolded canonical skill name.
    contexts_by_skill: Dict[str, List[str]] = {}
    for span in raw_spans:
        key = str(span.get("skill", "")).strip().casefold()
        if not key:
            continue
        ctx = _classify_context(resume_text, int(span["start"]), int(span["end"]))
        contexts_by_skill.setdefault(key, []).append(ctx)

    # Fallback scan for any extracted skill not present in extract_skill_spans output.
    missing_from_spans = [s for s in resume_skills if s.strip().casefold() not in contexts_by_skill]
    if missing_from_spans:
        for span in _find_fallback_skill_spans(resume_text, missing_from_spans):
            key = str(span.get("skill", "")).strip().casefold()
            if key:
                ctx = _classify_context(resume_text, int(span["start"]), int(span["end"]))
                contexts_by_skill.setdefault(key, []).append(ctx)

    negated_keys: set[str] = set()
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

    # Measure JD skill corroboration (demonstrated vs mentioned-only) on non-negated matches.
    jd_map: Dict[str, str] = {}
    for s in job_skills:
        clean = str(s).strip()
        if clean:
            jd_map.setdefault(clean.casefold(), clean)
    found_keys = skill_set(filtered)
    matched_jd_keys = [k for k in jd_map if k in found_keys]
    demo_names: List[str] = []
    ment_names: List[str] = []
    for key in matched_jd_keys:
        ctxs = [c for c in contexts_by_skill.get(key, []) if c != "negated"]
        if any(c == "demonstrated" for c in ctxs):
            demo_names.append(jd_map[key])
        else:
            ment_names.append(jd_map[key])

    info["matched_jd_skills_total"] = len(matched_jd_keys)
    info["demonstrated_jd_skills"] = demo_names
    info["mentioned_only_jd_skills"] = ment_names

    if cfg.dampen_keyword_stuffing and matched_jd_keys:
        n_demo = len(demo_names)
        n_ment = len(ment_names)
        weight_sum = (1.0 * n_demo) + (cfg.uncorroborated_mention_weight * n_ment)
        info["evidence_factor"] = weight_sum / len(matched_jd_keys)

    return filtered, info


def compute_candidate_features(
    resume_text: str,
    resume_skills: Sequence[str],
    job_features: JobFeatures,
    job_skills: Sequence[str],
    extractor: Any,
    cfg: CandidateMitigationConfig,
    preprocess_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Features, MitigationAudit]:
    """Build shared ``pipeline.scoring.Features`` applying opt-in skill/evidence mitigations."""
    raw_features = job_features.compare(resume_text, resume_skills)
    audit = MitigationAudit(
        name_line_stripped=bool((preprocess_meta or {}).get("name_line_stripped", False)),
        contact_lines_stripped=int((preprocess_meta or {}).get("contact_lines_stripped", 0)),
        inline_contacts_stripped=int((preprocess_meta or {}).get("inline_contacts_stripped", 0)),
        formatting_canonicalized=bool((preprocess_meta or {}).get("formatting_canonicalized", False)),
        raw_skill_overlap=raw_features.skill_overlap,
        raw_skill_coverage=raw_features.skill_coverage,
        raw_keyword_overlap=raw_features.keyword_overlap,
    )

    if not (cfg.filter_negated_skills or cfg.dampen_keyword_stuffing):
        audit.adjusted_skill_overlap = raw_features.skill_overlap
        audit.adjusted_skill_coverage = raw_features.skill_coverage
        audit.adjusted_keyword_overlap = raw_features.keyword_overlap
        return raw_features, audit

    filtered_skills, info = classify_and_filter_skills(
        resume_text=resume_text,
        resume_skills=resume_skills,
        job_skills=job_skills,
        extractor=extractor,
        cfg=cfg,
    )
    kw_text = resume_text
    if cfg.filter_negated_skills and cfg.exclude_negated_skill_keywords and info["negated_skills_filtered"]:
        kw_text = _strip_negated_skill_tokens(resume_text, info["negated_skills_filtered"])

    filtered_features = job_features.compare(kw_text, filtered_skills)
    factor = float(info["evidence_factor"])

    adj_skill_overlap = filtered_features.skill_overlap * factor
    adj_skill_cov = (
        filtered_features.skill_coverage * factor
        if filtered_features.skill_coverage is not None
        else None
    )
    adj_kw_overlap = filtered_features.keyword_overlap
    if cfg.dampen_keyword_stuffing and info["matched_jd_skills_total"] > 0:
        # Also apply evidence factor to keyword overlap when zero JD skills are demonstrated,
        # preventing a bare keyword dump from retaining full keyword Jaccard credit.
        # Note: if a terse real resume has zero action verbs, it will also be dampened —
        # this trade-off is explicitly measured by terse_vs_stuffing_probes.
        if len(info["demonstrated_jd_skills"]) == 0:
            adj_kw_overlap = filtered_features.keyword_overlap * factor

    final_features = Features(
        skill_overlap=adj_skill_overlap,
        keyword_overlap=adj_kw_overlap,
        skill_coverage=adj_skill_cov,
        matched_skills=filtered_features.matched_skills,
        unmatched_skills=filtered_features.unmatched_skills,
    )

    audit.negated_skills_filtered = list(info["negated_skills_filtered"])
    audit.matched_jd_skills_total = int(info["matched_jd_skills_total"])
    audit.demonstrated_jd_skills = list(info["demonstrated_jd_skills"])
    audit.mentioned_only_jd_skills = list(info["mentioned_only_jd_skills"])
    audit.evidence_factor = factor
    audit.explicit_keyword_dump_detected = bool(info["explicit_keyword_dump_detected"])
    audit.adjusted_skill_overlap = adj_skill_overlap
    audit.adjusted_skill_coverage = adj_skill_cov
    audit.adjusted_keyword_overlap = adj_kw_overlap
    return final_features, audit


class NeuralOutputCache:
    """Optional read-through cache for exact (job_description, target_cat, text) neural outputs.

    Ensures repeated ablations over identical preprocessed text are bit-exact
    without re-running redundant DistilBERT/BERT CPU forward passes.
    """

    def __init__(self) -> None:
        self.tier2: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.tier1: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.extraction: Dict[str, Tuple[Dict[str, Any], List[str]]] = {}


def rank_with_mitigation(
    pipeline: TriadRankPipeline,
    job_description: str,
    job_category: str,
    candidates: Sequence[Mapping[str, Any]],
    top_k: Optional[int] = None,
    cfg: Optional[CandidateMitigationConfig] = None,
    cache: Optional[NeuralOutputCache] = None,
) -> Tuple[List[CandidateResult], Dict[str, MitigationAudit], Dict[str, float]]:
    """Run TriadRank's real models with an opt-in mitigation config (non-invasive).

    Uses the exact same ``pipeline.extractor``, ``pipeline.model2``,
    ``pipeline.model1``, and ``pipeline.policy.explain(...)`` as production,
    without mutating any pipeline state or live defaults.
    """
    active_cfg = cfg or baseline_config()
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

    # Tier 3: preprocess + extract + optional negation/stuffing mitigation.
    t3 = time.perf_counter()
    job_skills = pipeline.extractor.extract_skills_list(job_description) if pipeline.tier3_use_skill_overlap else []
    job_features = JobFeatures(job_description, job_skills)

    tier3_rows: List[Dict[str, Any]] = []
    audits: Dict[str, MitigationAudit] = {}

    for cand in candidates:
        cid = str(cand.get("id", "unknown"))
        raw_text = str(cand.get("text", ""))
        proc_text, prep_meta = preprocess_resume_text(raw_text, active_cfg)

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

        features, audit = compute_candidate_features(
            resume_text=proc_text,
            resume_skills=resume_skills,
            job_features=job_features,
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

    # Tier 2: CategoryEncoder (re-run on exact preprocessed text when uncached).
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

    # Tier 1: CrossEncoder (re-run on exact preprocessed text when uncached).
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

    # Combine via shared ScoringPolicy.explain(...) — identical math to production!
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
                    "evidence_factor": audits[row["id"]].evidence_factor,
                    "negated_skills_filtered": list(audits[row["id"]].negated_skills_filtered),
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
