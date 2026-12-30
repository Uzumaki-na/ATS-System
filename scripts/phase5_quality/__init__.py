"""Phase 5 opt-in model quality audit remediation package.

Provides reproducible, opt-in, non-invasive candidate mitigations evaluated
alongside the unmodified production TriadRankPipeline and shared ScoringPolicy.
Nothing in this package modifies live defaults, model checkpoints, datasets,
or historical Phase 1-4 evidence artifacts.
"""

from scripts.phase5_quality.mitigation import (
    CandidateMitigationConfig,
    MitigationAudit,
    baseline_config,
    candidate_v1_config,
    canonicalize_resume_formatting,
    classify_and_filter_skills,
    compute_candidate_features,
    preprocess_resume_text,
    rank_with_mitigation,
    strip_identity_and_contacts,
)

from scripts.phase5_quality.mitigation_v2 import (
    CandidateMitigationV2Config,
    MitigationV2Audit,
    augment_skills_with_jd_terms,
    candidate_v2_config,
    compute_candidate_features_v2,
    extract_jd_augmented_terms,
    parse_resume_sections,
    preprocess_resume_text_v2,
    rank_with_mitigation_v2,
    v2_baseline_config,
    v2_context_only_config,
    v2_extraction_only_config,
)

__all__ = [
    "CandidateMitigationConfig",
    "CandidateMitigationV2Config",
    "MitigationAudit",
    "MitigationV2Audit",
    "augment_skills_with_jd_terms",
    "baseline_config",
    "candidate_v1_config",
    "candidate_v2_config",
    "canonicalize_resume_formatting",
    "classify_and_filter_skills",
    "compute_candidate_features",
    "compute_candidate_features_v2",
    "extract_jd_augmented_terms",
    "parse_resume_sections",
    "preprocess_resume_text",
    "preprocess_resume_text_v2",
    "rank_with_mitigation",
    "rank_with_mitigation_v2",
    "strip_identity_and_contacts",
    "v2_baseline_config",
    "v2_context_only_config",
    "v2_extraction_only_config",
]
