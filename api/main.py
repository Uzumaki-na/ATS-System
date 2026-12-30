"""
FastAPI Application for TriadRank ATS
REST API for resume ranking and scoring.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException
from typing import Any, List, Optional, Dict
from enum import Enum
from contextlib import asynccontextmanager
import anyio
import json
import logging
from pathlib import Path
import re
import threading
import time
import uuid
from datetime import datetime, timezone
import os

from api.concurrency import (
    BoundedAdmissionController,
    ClientDisconnectedError,
    InferenceOverloadError,
    OVERLOAD_ERROR_CODES,
)
from api.observability import ObservabilityManager
from api.rate_limit import (
    BoundedRateLimiter,
    RateLimitMiddleware,
    parse_trusted_proxies,
)
from api.security import (
    AuthMiddleware,
    BodySizeLimitMiddleware,
    ObservabilityMiddleware,
    PayloadTooLargeError,
    SecretRedactionFilter,
    SecurityHeadersMiddleware,
    is_auth_required,
    resolve_cors_origins,
)
from api.version import get_app_version
from pipeline.evidence import build_candidate_evidence, build_jd_evidence
from pipeline.inference import TriadRankPipeline, CandidateResult
from pipeline.registry import load_registry_summary
from config import config
from api.uploads import DocumentStatus, prepare_uploads
from pipeline.scoring import Breakdown, Mode, keywords as extract_keywords


# Configure logging with credential/PII redaction filter
logging.basicConfig(level=logging.INFO)
_redaction_filter = SecretRedactionFilter()
_api_logger = logging.getLogger("api")
if not any(isinstance(f, SecretRedactionFilter) for f in _api_logger.filters):
    _api_logger.addFilter(_redaction_filter)
logger = logging.getLogger(__name__)


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw.strip())
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


APP_VERSION = get_app_version()

# Global pipeline instance
pipeline = None
# Model instances and lazy extractors are shared. Blocking endpoints run in
# AnyIO's worker thread pool behind bounded async admission so health checks
# remain responsive during inference saturation.
_inference_lock = threading.Lock()
admission = BoundedAdmissionController()
observability = ObservabilityManager(version=APP_VERSION)
_REGISTRY_PATH = Path(
    os.environ.get("MODEL_REGISTRY_PATH")
    or str(Path(__file__).resolve().parent.parent / "docs" / "phase4" / "model_registry.json")
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global pipeline, admission
    # On real restart after shutdown, attach a fresh controller so the closed
    # controller remains closed and any in-flight workers keep their own permits.
    if admission.is_shutting_down:
        admission = BoundedAdmissionController(
            max_concurrency=admission.max_concurrency,
            max_queue=admission.max_queue,
            queue_timeout_seconds=admission.queue_timeout_seconds,
            retry_after_seconds=admission.retry_after_seconds,
        )
    logger.info("Starting TriadRank ATS API...")
    
    # Initialize pipeline on startup
    try:
        # MODEL_DEVICE env overrides config (docker-compose sets cpu; config.yaml
        # defaults to cuda). Falls back to config['inference']['device'] if unset.
        device = os.environ.get("MODEL_DEVICE") or config['inference']['device']
        pipeline = TriadRankPipeline(
            model1_path=config['models']['cross_encoder'].get('save_path'),
            model2_path=config['models']['category_encoder'].get('save_path'),
            model3_spacy_model=config['models']['extractor'].get('spacy_model', 'en_core_web_sm'),
            device=device,
            top_k=config['inference']['top_k'],
            category_penalty=config['penalties']['category_mismatch']
        )
        logger.info("Pipeline initialized successfully")
    except Exception as e:
        # Fail-fast: a model server that can't load trained weights must not
        # silently serve noise. Log loud, set pipeline=None so /health reports
        # degraded (503), and let Docker's restart policy decide the rest.
        logger.error("Failed to initialize pipeline (%s)", type(e).__name__)
        pipeline = None
    
    yield
    
    # Cleanup on shutdown: permanently close the torn-down controller so queued
    # waiters are rejected and active slots are never cleared.
    old_admission = admission
    old_admission.begin_shutdown()
    logger.info("Shutting down TriadRank ATS API...")
    # Attach a fresh controller for direct in-process reuse of `app` without
    # re-entering lifespan (existing TestClient integration tests) while keeping
    # `old_admission` permanently closed.
    admission = BoundedAdmissionController(
        max_concurrency=old_admission.max_concurrency,
        max_queue=old_admission.max_queue,
        queue_timeout_seconds=old_admission.queue_timeout_seconds,
        retry_after_seconds=old_admission.retry_after_seconds,
    )


# Create FastAPI app
app = FastAPI(
    title="TriadRank ATS API",
    description="3-Tier Resume Scoring and Ranking System",
    version=APP_VERSION,
    lifespan=lifespan
)

# Upload, payload, field & rate-limit guards (configurable via env vars; 0 disables rate limit)
MAX_PDF_FILES = _env_int("MAX_PDF_FILES", 20, minimum=1)
MAX_PDF_BYTES = _env_int("MAX_PDF_BYTES", 10 * 1024 * 1024, minimum=1)  # 10 MB/file
MAX_BATCH_BYTES = _env_int("MAX_BATCH_BYTES", 25 * 1024 * 1024, minimum=1)  # 25 MB sum of files
MAX_MULTIPART_OVERHEAD_BYTES = _env_int("MAX_MULTIPART_OVERHEAD_BYTES", 1 * 1024 * 1024, minimum=0)
MAX_JOB_DESCRIPTION_CHARS = _env_int("MAX_JOB_DESCRIPTION_CHARS", 30_000, minimum=1)
MAX_RESUME_TEXT_CHARS = _env_int("MAX_RESUME_TEXT_CHARS", 100_000, minimum=1)
MAX_CANDIDATE_ID_CHARS = _env_int("MAX_CANDIDATE_ID_CHARS", 256, minimum=1)
MAX_CANDIDATES = _env_int("MAX_CANDIDATES", 100, minimum=1)
MAX_TOP_K = _env_int("MAX_TOP_K", 1000, minimum=1)
MAX_JSON_BODY_BYTES = _env_int("MAX_JSON_BODY_BYTES", 5 * 1024 * 1024, minimum=1)
MAX_FORM_FIELDS = _env_int("MAX_FORM_FIELDS", 10, minimum=3)
MAX_FORM_PART_BYTES = _env_int(
    "MAX_FORM_PART_BYTES",
    max(128 * 1024, MAX_JOB_DESCRIPTION_CHARS * 4 + 4096),
    minimum=1024,
)

RATE_LIMIT_PER_MINUTE = _env_int(
    "RATE_LIMIT_PER_MINUTE",
    int(config.get("api", {}).get("rate_limit", 100)),
    minimum=0,
)
RATE_LIMIT_MAX_KEYS = _env_int("RATE_LIMIT_MAX_KEYS", 10_000, minimum=1)
TRUSTED_PROXIES = parse_trusted_proxies()

_RATE_LIMITED_PATHS = frozenset({"/rank", "/rank/single", "/rank/pdf", "/extract"})
_JSON_LIMITED_PATHS = frozenset({"/rank", "/rank/single", "/extract"})
_ALLOWED_PDF_FORM_FIELDS = frozenset({"job_description", "job_category", "top_k", "files"})
_NON_NEGATIVE_INT_RE = re.compile(r"^[0-9]+$")
_rate_limiter = BoundedRateLimiter(max_keys=RATE_LIMIT_MAX_KEYS, window_seconds=60.0)


def _body_size_limit_for_path(path: str) -> Optional[int]:
    if path == "/rank/pdf":
        return MAX_BATCH_BYTES + MAX_MULTIPART_OVERHEAD_BYTES
    if path in _JSON_LIMITED_PATHS:
        return MAX_JSON_BODY_BYTES
    return None


# Middleware registration order is LIFO (last added = outermost):
#   CORSMiddleware -> SecurityHeadersMiddleware -> ObservabilityMiddleware
#   -> RateLimitMiddleware -> AuthMiddleware -> BodySizeLimitMiddleware
app.add_middleware(BodySizeLimitMiddleware, limit_resolver=_body_size_limit_for_path)
app.add_middleware(AuthMiddleware)
app.add_middleware(
    RateLimitMiddleware,
    limiter=_rate_limiter,
    limited_paths=_RATE_LIMITED_PATHS,
    limit_resolver=lambda: RATE_LIMIT_PER_MINUTE,
    trusted_proxies_resolver=lambda: TRUSTED_PROXIES,
)
app.add_middleware(
    ObservabilityMiddleware,
    observability_resolver=lambda: observability,
    overload_error_codes=OVERLOAD_ERROR_CODES,
)
app.add_middleware(SecurityHeadersMiddleware)

# CORS middleware — explicit origins only; never pair allow_credentials=True with wildcard "*"
_cors_origins = resolve_cors_origins(config.get("api", {}).get("cors_origins"))
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
    expose_headers=["Retry-After", "X-Error-Code", "X-Request-ID", "WWW-Authenticate"],
)


# ============================================
# Pydantic Models for Request/Response
# ============================================

class JobCategory(str, Enum):
    """Supported job categories."""
    ACCOUNTANT = "ACCOUNTANT"
    ADVOCATE = "ADVOCATE"
    AGRICULTURE = "AGRICULTURE"
    APPAREL = "APPAREL"
    ARTS = "ARTS"
    AUTOMOBILE = "AUTOMOBILE"
    AVIATION = "AVIATION"
    BANKING = "BANKING"
    BPO = "BPO"
    BUSINESS_DEVELOPMENT = "BUSINESS-DEVELOPMENT"
    CHEF = "CHEF"
    CONSTRUCTION = "CONSTRUCTION"
    CONSULTANT = "CONSULTANT"
    DESIGNER = "DESIGNER"
    DIGITAL_MEDIA = "DIGITAL-MEDIA"
    ENGINEERING = "ENGINEERING"
    FINANCE = "FINANCE"
    FITNESS = "FITNESS"
    HEALTHCARE = "HEALTHCARE"
    HUMAN_RESOURCES = "HUMAN-RESOURCES"
    INFORMATION_TECHNOLOGY = "INFORMATION-TECHNOLOGY"
    PUBLIC_RELATIONS = "PUBLIC-RELATIONS"
    SALES = "SALES"
    TEACHER = "TEACHER"


def _validate_bounded_nonblank(value: Any, max_chars: int, label: str) -> Any:
    if not isinstance(value, str):
        return value
    if len(value) > max_chars:
        raise ValueError(f"{label} must be at most {max_chars} characters.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{label} must not be blank.")
    return stripped


class CandidateInput(BaseModel):
    """Input candidate for ranking."""
    id: str = Field(..., description="Unique candidate identifier")
    text: str = Field(..., description="Resume text content")

    @field_validator("id", mode="before")
    @classmethod
    def validate_id(cls, value: Any) -> Any:
        return _validate_bounded_nonblank(value, MAX_CANDIDATE_ID_CHARS, "Candidate ID")

    @field_validator("text", mode="before")
    @classmethod
    def validate_text(cls, value: Any) -> Any:
        return _validate_bounded_nonblank(value, MAX_RESUME_TEXT_CHARS, "Candidate text")


class RankRequest(BaseModel):
    """Request body for ranking candidates."""
    job_description: str = Field(..., description="Job description text")
    job_category: JobCategory = Field(..., description="Target job category")
    candidates: List[CandidateInput] = Field(..., min_length=1, description="List of candidates to rank")
    top_k: Optional[int] = Field(None, ge=0, strict=True, description="Maximum number of final results")

    @field_validator("job_description", mode="before")
    @classmethod
    def validate_job_description(cls, value: Any) -> Any:
        return _validate_bounded_nonblank(value, MAX_JOB_DESCRIPTION_CHARS, "Job description")

    @field_validator("candidates")
    @classmethod
    def validate_candidates(cls, candidates: List[CandidateInput]) -> List[CandidateInput]:
        if len(candidates) > MAX_CANDIDATES:
            raise ValueError(f"At most {MAX_CANDIDATES} candidates are allowed.")
        if len({c.id for c in candidates}) != len(candidates):
            raise ValueError("Candidate IDs must be unique")
        return candidates

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and value > MAX_TOP_K:
            raise ValueError(f"top_k must be at most {MAX_TOP_K}.")
        return value


class SingleRankRequest(BaseModel):
    """JSON body for single-candidate ranking."""
    candidate_text: str = Field(..., description="Resume text content")
    job_description: str = Field(..., description="Job description text")
    job_category: JobCategory = Field(..., description="Target job category")

    @field_validator("candidate_text", mode="before")
    @classmethod
    def validate_candidate_text(cls, value: Any) -> Any:
        return _validate_bounded_nonblank(value, MAX_RESUME_TEXT_CHARS, "Candidate text")

    @field_validator("job_description", mode="before")
    @classmethod
    def validate_job_description(cls, value: Any) -> Any:
        return _validate_bounded_nonblank(value, MAX_JOB_DESCRIPTION_CHARS, "Job description")


class ExtractRequest(BaseModel):
    """JSON body for entity extraction."""
    resume_text: str = Field(..., description="Resume text content")

    @field_validator("resume_text")
    @classmethod
    def validate_resume_text(cls, value: str) -> str:
        if len(value) > MAX_RESUME_TEXT_CHARS:
            raise ValueError(f"Resume text must be at most {MAX_RESUME_TEXT_CHARS} characters.")
        return value


class LabelProbability(BaseModel):
    """Label probability distribution."""
    good_fit: float
    potential_fit: float
    bad_fit: float


class CategoryResult(BaseModel):
    """Category validation result."""
    predicted: str
    match: bool
    confidence: float


class CandidateOutput(BaseModel):
    """Output candidate ranking result."""
    rank: int
    candidate_id: str
    final_score: float
    raw_score: float
    label: str
    label_probabilities: LabelProbability
    category: CategoryResult
    penalty_factor: float = 1.0
    skill_overlap: float
    keyword_overlap: float
    skills: List[str]
    experience_years: float
    education: List[str]
    processing_time: float = Field(description="Deprecated batch duration in seconds. Use processing_time_seconds.")
    document_id: Optional[str] = None
    score_breakdown: Optional[Breakdown] = None
    skill_coverage: Optional[float] = None
    matched_job_skills: List[str] = Field(default_factory=list)
    unmatched_job_skills: List[str] = Field(default_factory=list)
    evidence: Optional[Dict[str, Any]] = None
    evidence_tier: Optional[str] = None
    evidence_factor: Optional[float] = None
    keyword_dump_detected: Optional[bool] = None
    negated_skills_filtered: List[str] = Field(default_factory=list)
    augmented_skills: List[str] = Field(default_factory=list)


class RankResponse(BaseModel):
    """Response body for ranking operation."""
    job_id: str
    job_category: str
    total_candidates: int
    returned_candidates: int
    processing_time_seconds: float
    results: List[CandidateOutput]
    retrieval_k: Optional[int] = None
    scoring_mode: Optional[Mode] = None
    ranking_version: Optional[str] = None
    scored_candidates: int
    documents: List[DocumentStatus] = Field(default_factory=list)
    jd_evidence: Optional[Dict[str, Any]] = None


class SingleRankResponse(BaseModel):
    """Typed single-candidate ranking response retaining legacy keys additively."""
    candidate_id: str
    final_score: float
    raw_score: float
    label: str
    label_probabilities: Dict[str, float]
    normalized_label_probabilities: LabelProbability
    category: CategoryResult
    category_match: bool
    category_predicted: str
    penalty_factor: float = 1.0
    skill_overlap: float
    keyword_overlap: float
    skills: List[str]
    experience_years: float
    education: List[str]
    score_breakdown: Optional[Breakdown] = None
    skill_coverage: Optional[float] = None
    matched_job_skills: List[str] = Field(default_factory=list)
    unmatched_job_skills: List[str] = Field(default_factory=list)
    evidence: Optional[Dict[str, Any]] = None
    evidence_tier: Optional[str] = None
    evidence_factor: Optional[float] = None
    keyword_dump_detected: Optional[bool] = None
    negated_skills_filtered: List[str] = Field(default_factory=list)
    augmented_skills: List[str] = Field(default_factory=list)
    jd_evidence: Optional[Dict[str, Any]] = None
    processing_time_seconds: float
    scoring_mode: Optional[Mode] = None
    ranking_version: Optional[str] = None


class CapabilitiesResponse(BaseModel):
    """Public effective runtime capability limits for clients."""
    version: str
    max_pdf_files: int
    max_pdf_bytes: int
    max_batch_bytes: int
    max_job_description_chars: int
    auth_required: bool
    ranking_version: str = "v2"


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    pipeline_ready: bool
    models_loaded: bool
    gliner_status: Optional[str] = None
    timestamp: str


class CategoryListResponse(BaseModel):
    """List of supported categories."""
    categories: List[str]
    count: int


# ============================================
# API Endpoints
# ============================================

@app.get("/", summary="API Root")
async def root():
    """API root endpoint."""
    return {
        "name": "TriadRank ATS API",
        "version": get_app_version(),
        "docs": "/docs"
    }


@app.get("/capabilities", response_model=CapabilitiesResponse, summary="API Capabilities")
async def capabilities():
    """Public effective upload, text, and authentication capability contract."""
    active_rv = (
        getattr(pipeline, "ranking_version", None)
        or os.environ.get("TRIADRANK_RANKING_VERSION")
        or config.get("inference", {}).get("scoring", {}).get("ranking_version", "v2")
    )
    return CapabilitiesResponse(
        version=get_app_version(),
        max_pdf_files=MAX_PDF_FILES,
        max_pdf_bytes=MAX_PDF_BYTES,
        max_batch_bytes=MAX_BATCH_BYTES,
        max_job_description_chars=MAX_JOB_DESCRIPTION_CHARS,
        auth_required=is_auth_required(),
        ranking_version=str(active_rv).strip().lower(),
    )


@app.get("/health", response_model=HealthResponse, summary="Health Check")
async def health_check():
    """
    Check the health status of the API and pipeline.

    Returns HTTP 503 (Service Unavailable) when not healthy so Docker
    healthchecks + orchestrators actually notice a broken container, instead
    of 200-with-status=degraded which the prior version emitted and which lets
    a random-weight fallback sail past every gate.
    """
    global pipeline

    pipeline_ready = pipeline is not None
    models_loaded = False

    if pipeline_ready:
        # models_loaded now reflects TRAINED weights, not mere attribute presence
        # (the old check passed for random-fallback models too). _models_trained
        # is set in pipeline._init_models: False if ALLOW_RANDOM_FALLBACK was used.
        models_loaded = bool(getattr(pipeline, '_models_trained', False))

    healthy = pipeline_ready and models_loaded
    status = "healthy" if healthy else "degraded"
    gliner_status = None
    if pipeline_ready and getattr(pipeline, "extractor", None) is not None:
        gliner_status = getattr(pipeline.extractor, "gliner_status", None)

    response = HealthResponse(
        status=status,
        pipeline_ready=pipeline_ready,
        models_loaded=models_loaded,
        gliner_status=gliner_status,
        timestamp=datetime.now(timezone.utc).isoformat()
    )
    if not healthy:
        raise HTTPException(status_code=503, detail=response.model_dump())
    return response


@app.get("/categories", response_model=CategoryListResponse, summary="List Categories")
async def list_categories():
    """
    List all supported job categories.
    """
    categories = list(config['categories']['id_to_name'].values())
    
    return CategoryListResponse(
        categories=categories,
        count=len(categories)
    )


def _require_pipeline() -> TriadRankPipeline:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    return pipeline


def _processing_error(operation: str, exc: Optional[BaseException] = None) -> HTTPException:
    reference = str(uuid.uuid4())
    error_type = type(exc).__name__ if exc is not None else "UnknownError"
    logger.error("%s failed (request %s, error_type=%s)", operation, reference, error_type)
    return HTTPException(
        status_code=500,
        detail=f"Could not complete {operation}. Reference {reference}.",
        headers={"X-Request-ID": reference, "X-Error-Code": f"{operation}_failed"},
    )


def _candidate_output(
    result: CandidateResult,
    rank: int,
    doc: Optional[DocumentStatus] = None,
    evidence: Optional[Dict[str, Any]] = None,
) -> CandidateOutput:
    features = getattr(result, "features", None)
    meta = result.metadata or {}
    return CandidateOutput(
        rank=rank,
        candidate_id=doc.candidate_id if doc else result.candidate_id,
        document_id=doc.document_id if doc else None,
        final_score=round(result.final_score, 4),
        raw_score=round(result.raw_score, 4),
        label=result.label,
        label_probabilities=LabelProbability(
            good_fit=result.label_probabilities.get("Good Fit", 0),
            potential_fit=result.label_probabilities.get("Potential Fit", 0),
            bad_fit=result.label_probabilities.get("Bad Fit", 0),
        ),
        category=CategoryResult(
            predicted=result.category_predicted,
            match=result.category_match,
            confidence=round(result.category_confidence, 4),
        ),
        penalty_factor=round(float(meta.get("penalty_factor", 1.0)), 4),
        skill_overlap=round(result.skill_overlap, 4),
        keyword_overlap=round(result.keyword_overlap, 4),
        skills=result.ner_skills or [],
        experience_years=result.experience_years or 0,
        education=[e["raw"] for e in (result.education or []) if e.get("raw")],
        processing_time=round(result.processing_time, 4),
        score_breakdown=getattr(result, "score_breakdown", None),
        skill_coverage=features.skill_coverage if features else None,
        matched_job_skills=features.matched_skills if features else [],
        unmatched_job_skills=features.unmatched_skills if features else [],
        evidence=evidence,
        evidence_tier=meta.get("evidence_tier"),
        evidence_factor=round(float(meta["evidence_factor"]), 4) if meta.get("evidence_factor") is not None else None,
        keyword_dump_detected=bool(meta["explicit_keyword_dump_detected"]) if "explicit_keyword_dump_detected" in meta else None,
        negated_skills_filtered=list(meta.get("negated_skills_filtered") or []),
        augmented_skills=list(meta.get("augmented_resume_matches") or []),
    )


def _derive_job_skills(engine: TriadRankPipeline, description: str, results: List[CandidateResult]) -> List[str]:
    """Use the exact JD skill set produced during scoring when available."""
    for result in results:
        features = getattr(result, "features", None)
        if features is not None:
            combined = list(features.matched_skills or []) + list(features.unmatched_skills or [])
            if combined:
                return combined
    extractor = getattr(engine, "extractor", None)
    if extractor is not None and callable(getattr(extractor, "extract_skills_list", None)):
        try:
            return list(extractor.extract_skills_list(description) or [])
        except Exception:
            logger.debug("Fallback JD skill extraction skipped during evidence build")
    return []


def _overload_response(exc: InferenceOverloadError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message,
            "code": exc.code,
            "retryable": True,
        },
        headers={
            "Retry-After": str(exc.retry_after_seconds),
            "X-Error-Code": exc.code,
        },
    )


def _rank_batch(
    engine: TriadRankPipeline,
    description: str,
    category: JobCategory,
    candidates: list[dict],
    top_k: Optional[int],
    started: float,
    documents: Optional[list[DocumentStatus]] = None,
) -> RankResponse:
    limit = config["inference"]["top_k"] if top_k is None else top_k
    by_id = {doc.document_id: doc for doc in documents or []}
    cand_by_id = {c["id"]: c for c in candidates}
    try:
        with observability.stage_span("inference_total"):
            with _inference_lock:
                rank_kwargs: Dict[str, Any] = {
                    "job_description": description,
                    "job_category": category.value,
                    "candidates": candidates,
                    "top_k": limit,
                }
                if getattr(engine, "_supports_stage_callback", False):
                    rank_kwargs["stage_callback"] = observability.record_stage
                results = engine.rank_candidates(**rank_kwargs)
                scoring_mode = getattr(engine, "scoring_mode", None)
                extractor = getattr(engine, "extractor", None)
                with observability.stage_span("evidence_build"):
                    job_skills = _derive_job_skills(engine, description, results)
                    jd_evidence = build_jd_evidence(
                        description,
                        job_skills,
                        extractor=extractor,
                        scoring_mode=scoring_mode,
                    )
                    job_kw = extract_keywords(description)
                    outputs = []
                    for rank, result in enumerate(results, 1):
                        doc = by_id[result.candidate_id] if documents else None
                        if doc:
                            doc.status = "ranked"
                        cand_entry = cand_by_id.get(result.candidate_id, {})
                        features = getattr(result, "features", None)
                        evidence = build_candidate_evidence(
                            resume_text=cand_entry.get("text", ""),
                            jd_evidence=jd_evidence,
                            extractor=extractor,
                            score_breakdown=getattr(result, "score_breakdown", None),
                            category_predicted=result.category_predicted,
                            category_target=category.value,
                            category_confidence=result.category_confidence,
                            category_factor=float((result.metadata or {}).get("penalty_factor", 1.0)),
                            job_keywords=job_kw,
                            matched_job_skills=features.matched_skills if features else [],
                            pages=cand_entry.get("pages"),
                            experience_years=result.experience_years or 0,
                            education=result.education or [],
                        )
                        outputs.append(_candidate_output(result, rank, doc, evidence=evidence))
        depth = getattr(engine, "retrieval_k", None)
        return RankResponse(
            job_id=str(uuid.uuid4()),
            job_category=category.value,
            total_candidates=len(candidates),
            scored_candidates=min(len(candidates), depth or len(candidates)) if limit else 0,
            returned_candidates=len(outputs),
            processing_time_seconds=round(time.perf_counter() - started, 4),
            results=outputs,
            retrieval_k=depth,
            scoring_mode=scoring_mode,
            ranking_version=getattr(engine, "ranking_version", None),
            documents=documents or [],
            jd_evidence=jd_evidence,
        )
    except Exception as exc:
        raise _processing_error("ranking", exc) from exc


def _record_queue_wait(wait_ms: float, outcome: str) -> None:
    observability.record_stage("queue_wait", wait_ms, outcome)


async def _run_admitted(http_request: Request, fn, *args):
    try:
        async with admission.slot(on_wait_complete=_record_queue_wait):
            if await http_request.is_disconnected():
                raise ClientDisconnectedError()
            return await anyio.to_thread.run_sync(fn, *args, abandon_on_cancel=False)
    except ClientDisconnectedError:
        return JSONResponse(status_code=499, content={"detail": "Client disconnected."})
    except InferenceOverloadError as exc:
        return _overload_response(exc)


@app.post("/rank", response_model=RankResponse, summary="Rank Candidates")
async def rank_candidates(request: RankRequest, http_request: Request):
    """Rank a fixed retrieval pool and return up to top_k final results."""
    engine = _require_pipeline()
    started = time.perf_counter()
    candidates = [candidate.model_dump() for candidate in request.candidates]
    return await _run_admitted(
        http_request,
        _rank_batch,
        engine,
        request.job_description,
        request.job_category,
        candidates,
        request.top_k,
        started,
    )


def _rank_single_sync(engine: TriadRankPipeline, request: SingleRankRequest) -> SingleRankResponse:
    started = time.perf_counter()
    try:
        with observability.stage_span("inference_total"):
            with _inference_lock:
                result = engine.rank_single(
                    resume_text=request.candidate_text,
                    job_description=request.job_description,
                    job_category=request.job_category.value,
                )
                scoring_mode = getattr(engine, "scoring_mode", None)
                extractor = getattr(engine, "extractor", None)
                with observability.stage_span("evidence_build"):
                    job_skills = _derive_job_skills(engine, request.job_description, [result])
                    jd_evidence = build_jd_evidence(
                        request.job_description,
                        job_skills,
                        extractor=extractor,
                        scoring_mode=scoring_mode,
                    )
                    features = getattr(result, "features", None)
                    evidence = build_candidate_evidence(
                        resume_text=request.candidate_text,
                        jd_evidence=jd_evidence,
                        extractor=extractor,
                        score_breakdown=getattr(result, "score_breakdown", None),
                        category_predicted=result.category_predicted,
                        category_target=request.job_category.value,
                        category_confidence=result.category_confidence,
                        category_factor=float((result.metadata or {}).get("penalty_factor", 1.0)),
                        job_keywords=extract_keywords(request.job_description),
                        matched_job_skills=features.matched_skills if features else [],
                        experience_years=result.experience_years or 0,
                        education=result.education or [],
                    )
        output = _candidate_output(result, 1, evidence=evidence)
        return SingleRankResponse(
            candidate_id=output.candidate_id,
            final_score=output.final_score,
            raw_score=output.raw_score,
            label=output.label,
            label_probabilities=dict(result.label_probabilities or {}),
            normalized_label_probabilities=output.label_probabilities,
            category=output.category,
            category_match=result.category_match,
            category_predicted=result.category_predicted,
            penalty_factor=output.penalty_factor,
            skill_overlap=output.skill_overlap,
            keyword_overlap=output.keyword_overlap,
            skills=output.skills,
            experience_years=output.experience_years,
            education=output.education,
            score_breakdown=output.score_breakdown,
            skill_coverage=output.skill_coverage,
            matched_job_skills=output.matched_job_skills,
            unmatched_job_skills=output.unmatched_job_skills,
            evidence=output.evidence,
            evidence_tier=output.evidence_tier,
            evidence_factor=output.evidence_factor,
            keyword_dump_detected=output.keyword_dump_detected,
            negated_skills_filtered=output.negated_skills_filtered,
            augmented_skills=output.augmented_skills,
            jd_evidence=jd_evidence,
            processing_time_seconds=round(time.perf_counter() - started, 4),
            scoring_mode=scoring_mode,
            ranking_version=getattr(engine, "ranking_version", None),
        )
    except Exception as exc:
        raise _processing_error("ranking", exc) from exc


@app.post("/rank/single", response_model=SingleRankResponse, summary="Rank Single Candidate")
async def rank_single(request: SingleRankRequest, http_request: Request):
    """Keep the single-result category and label fields compatible while adding aligned fields."""
    engine = _require_pipeline()
    return await _run_admitted(http_request, _rank_single_sync, engine, request)


def _rank_pdfs_sync(
    engine: TriadRankPipeline,
    job_description: str,
    job_category: JobCategory,
    files: List[StarletteUploadFile],
    top_k: Optional[int],
    started: float,
) -> RankResponse:
    with observability.stage_span("pdf_parse"):
        candidates, documents = prepare_uploads(files, MAX_PDF_BYTES, max_batch_bytes=MAX_BATCH_BYTES)
    if not candidates:
        raise HTTPException(
            status_code=413 if any(d.code == "too_large" for d in documents) else 400,
            detail={
                "message": "No valid PDFs could be processed.",
                "documents": [d.model_dump() for d in documents],
            },
        )
    return _rank_batch(engine, job_description.strip(), job_category, candidates, top_k, started, documents)


def _validation_error(loc: List[Any], msg: str, err_type: str = "value_error") -> HTTPException:
    return HTTPException(
        status_code=422,
        detail=[{"type": err_type, "loc": loc, "msg": msg}],
    )


def _measure_upload_sizes(files: List[StarletteUploadFile]) -> int:
    total = 0
    for upload in files:
        stream = upload.file
        size = stream.seek(0, os.SEEK_END)
        stream.seek(0)
        total += size
    return total


@app.post(
    "/rank/pdf",
    response_model=RankResponse,
    summary="Rank Candidates from PDF Uploads",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["job_description", "job_category", "files"],
                        "properties": {
                            "job_description": {"type": "string"},
                            "job_category": {"type": "string", "enum": [c.value for c in JobCategory]},
                            "top_k": {"type": "integer", "minimum": 0},
                            "files": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"},
                            },
                        },
                    }
                }
            },
        }
    },
)
async def rank_pdfs(http_request: Request):
    """Return the shortlist plus an ordered processing outcome for every upload."""
    engine = _require_pipeline()
    content_type = http_request.headers.get("content-type", "")
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type != "multipart/form-data":
        raise _validation_error(["body"], "Expected multipart/form-data request.", "content_type")

    form = None
    try:
        try:
            form = await http_request.form(
                max_files=MAX_PDF_FILES,
                max_fields=MAX_FORM_FIELDS,
                max_part_size=MAX_FORM_PART_BYTES,
            )
        except (MultiPartException, StarletteHTTPException) as exc:
            if isinstance(exc, StarletteHTTPException) and exc.status_code != 400:
                raise
            raw_detail = exc.detail if isinstance(exc, StarletteHTTPException) else str(exc)
            message = str(raw_detail).lower()
            if "too many files" in message:
                raise HTTPException(
                    status_code=413,
                    detail=f"Too many files. Maximum allowed is {MAX_PDF_FILES}.",
                ) from exc
            if "exceeded maximum size" in message:
                raise HTTPException(
                    status_code=413,
                    detail="Form field exceeded maximum allowed size.",
                ) from exc
            if "too many fields" in message:
                raise _validation_error(["body"], f"Too many form fields (max {MAX_FORM_FIELDS}).") from exc
            raise HTTPException(status_code=400, detail="Invalid multipart form data.") from exc

        unexpected = sorted({key for key in form.keys() if key not in _ALLOWED_PDF_FORM_FIELDS})
        if unexpected:
            raise _validation_error(["body"], "Unexpected form field submitted.", "extra_forbidden")

        jd_values = form.getlist("job_description")
        if len(jd_values) != 1 or not isinstance(jd_values[0], str):
            raise _validation_error(["body", "job_description"], "Field required (single value).", "missing")
        raw_jd = jd_values[0]
        if len(raw_jd) > MAX_JOB_DESCRIPTION_CHARS:
            raise _validation_error(
                ["body", "job_description"],
                f"Job description must be at most {MAX_JOB_DESCRIPTION_CHARS} characters.",
                "string_too_long",
            )
        job_description = raw_jd.strip()
        if not job_description:
            raise _validation_error(["body", "job_description"], "Job description must not be blank.")

        cat_values = form.getlist("job_category")
        if len(cat_values) != 1 or not isinstance(cat_values[0], str):
            raise _validation_error(["body", "job_category"], "Field required (single value).", "missing")
        try:
            job_category = JobCategory(cat_values[0])
        except ValueError as exc:
            raise _validation_error(["body", "job_category"], "Invalid job category.", "enum") from exc

        top_k: Optional[int] = None
        top_k_values = form.getlist("top_k")
        if len(top_k_values) > 1:
            raise _validation_error(["body", "top_k"], "Multiple top_k values are not allowed.")
        if len(top_k_values) == 1:
            raw_top_k = top_k_values[0]
            if not isinstance(raw_top_k, str):
                raise _validation_error(["body", "top_k"], "top_k must be a non-negative integer.", "int_parsing")
            stripped_top_k = raw_top_k.strip()
            if stripped_top_k != "":
                if not _NON_NEGATIVE_INT_RE.match(stripped_top_k):
                    raise _validation_error(["body", "top_k"], "top_k must be a non-negative integer.", "int_parsing")
                top_k = int(stripped_top_k)
                if top_k > MAX_TOP_K:
                    raise _validation_error(
                        ["body", "top_k"],
                        f"top_k must be at most {MAX_TOP_K}.",
                        "less_than_equal",
                    )

        raw_files = form.getlist("files")
        if not raw_files:
            raise _validation_error(["body", "files"], "At least one PDF file is required.", "missing")
        files: List[StarletteUploadFile] = []
        for item in raw_files:
            if not isinstance(item, StarletteUploadFile):
                raise _validation_error(["body", "files"], "Each files entry must be a file upload.", "value_error")
            files.append(item)

        if len(files) > MAX_PDF_FILES:
            raise HTTPException(
                status_code=413,
                detail=f"Too many files ({len(files)}). Maximum allowed is {MAX_PDF_FILES}.",
            )

        total_bytes = _measure_upload_sizes(files)
        if total_bytes > MAX_BATCH_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Total upload size ({total_bytes:,} bytes) exceeds maximum batch limit "
                    f"of {MAX_BATCH_BYTES:,} bytes."
                ),
            )

        started = time.perf_counter()
        return await _run_admitted(
            http_request,
            _rank_pdfs_sync,
            engine,
            job_description,
            job_category,
            files,
            top_k,
            started,
        )
    finally:
        if form is not None:
            await form.close()


def _extract_sync(engine: TriadRankPipeline, resume_text: str) -> Dict[str, Any]:
    try:
        with observability.stage_span("tier3_extract"):
            with _inference_lock:
                return engine.extractor.extract(resume_text)
    except Exception as exc:
        raise _processing_error("extraction", exc) from exc


@app.post("/extract", summary="Extract Entities from Resume")
async def extract_entities(request: ExtractRequest, http_request: Request):
    """Extract entities from resume text."""
    engine = _require_pipeline()
    return await _run_admitted(http_request, _extract_sync, engine, request.resume_text)


@app.get("/diagnostics/phase2", summary="Get Phase 2 Aggregate Diagnostics")
def get_phase2_diagnostics():
    """Return read-only, aggregate Phase 2 evaluation diagnostics (zero raw private text)."""
    results_path = Path(__file__).resolve().parent.parent / "docs" / "phase2" / "results.json"
    if not results_path.is_file():
        raise HTTPException(status_code=404, detail="Phase 2 diagnostics artifact not available.")
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _processing_error("diagnostics", exc) from exc

    prov = raw.get("provenance") or {}
    ranking = raw.get("ranking") or {}
    cf = raw.get("counterfactuals") or {}
    cal = raw.get("calibration") or {}

    def _compact_cal(section: Dict[str, Any]) -> Dict[str, Any]:
        c_metrics = section.get("calibration") or {}
        cls_metrics = section.get("classification") or {}
        return {
            "available": bool(section.get("available")),
            "n_evaluated": section.get("n_evaluated"),
            "full_test_rows": section.get("full_test_rows"),
            "stratified_sample": section.get("stratified_sample"),
            "probability_source": section.get("probability_source"),
            "accuracy": c_metrics.get("accuracy"),
            "avg_confidence": c_metrics.get("avg_confidence"),
            "ece_10bin": c_metrics.get("ece_10bin"),
            "mce_10bin": c_metrics.get("mce_10bin"),
            "brier_multiclass_sum": c_metrics.get("brier_multiclass_sum"),
            "nll_log_loss": c_metrics.get("nll_log_loss"),
            "macro_f1": cls_metrics.get("macro_f1"),
            "weighted_f1": cls_metrics.get("weighted_f1"),
            "limitations": list(section.get("limitations") or []),
        }

    perturbations = {}
    for name, item in (cf.get("perturbations") or {}).items():
        if not isinstance(item, dict):
            continue
        perturbations[name] = {
            "n_queries": item.get("n_queries"),
            "total_pairs_tested": item.get("total_pairs_tested"),
            "score_delta_abs_mean": item.get("score_delta_abs_mean"),
            "score_delta_abs_max": item.get("score_delta_abs_max"),
            "rank_shift_abs_mean": item.get("rank_shift_abs_mean"),
            "rank_shift_abs_max": item.get("rank_shift_abs_max"),
            "pct_rank_changed": item.get("pct_rank_changed"),
            "spearman_rho_mean": item.get("spearman_rho_mean"),
            "top_k_churn_rate": item.get("top_k_churn_rate"),
            "label_flip_rate": item.get("label_flip_rate"),
            "category_flip_rate": item.get("category_flip_rate"),
        }

    ablations = {}
    for name, item in (ranking.get("ablations_macro") or {}).items():
        if not isinstance(item, dict):
            continue
        ablations[name] = {
            "description": item.get("description"),
            "mode": item.get("mode"),
            "n_queries": item.get("n_queries"),
            "ndcg_at_k": item.get("ndcg_at_k"),
            "ndcg_tie_aware_at_k": item.get("ndcg_tie_aware_at_k"),
            "pairwise_accuracy": item.get("pairwise_accuracy"),
            "recall_at_k": item.get("recall_at_k"),
        }

    return {
        "source_artifact": "docs/phase2/results.json",
        "generated_at_utc": prov.get("generated_at_utc"),
        "git_sha": prov.get("git_sha"),
        "device": prov.get("device"),
        "benchmark_id": ranking.get("benchmark_id"),
        "benchmark_source": prov.get("benchmark_source"),
        "is_human_judgment": bool(prov.get("benchmark_is_human_judgment", False)),
        "gliner_status": (prov.get("runtime") or {}).get("gliner_status"),
        "active_scoring_mode": ranking.get("active_scoring_mode"),
        "explicit_top_k": ranking.get("explicit_top_k"),
        "benchmark_summary": ranking.get("benchmark_summary"),
        "macro_metrics": ranking.get("macro_metrics"),
        "ablations_macro": ablations,
        "counterfactuals": {
            "disclaimer": cf.get("disclaimer"),
            "queries_tested": list(cf.get("queries_tested") or []),
            "top_k": cf.get("top_k"),
            "perturbations": perturbations,
        },
        "calibration": {
            "category_encoder": _compact_cal(cal.get("category_encoder") or {}),
            "cross_encoder": _compact_cal(cal.get("cross_encoder") or {}),
        },
        "contains_private_data": False,
    }


@app.get("/runtime/stats", summary="Get Live Aggregate Runtime Stats")
async def get_runtime_stats():
    """Return low-cardinality live runtime, queue, and observability counters."""
    pipeline_ready = pipeline is not None
    models_loaded = bool(getattr(pipeline, "_models_trained", False)) if pipeline_ready else False
    gliner_status = None
    if pipeline_ready and getattr(pipeline, "extractor", None) is not None:
        gliner_status = getattr(pipeline.extractor, "gliner_status", None)

    obs = observability.snapshot()
    return {
        "source": "live_runtime",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **obs,
        "concurrency": admission.snapshot(),
        "pipeline_ready": pipeline_ready,
        "models_loaded": models_loaded,
        "gliner_status": gliner_status,
        "registry": load_registry_summary(_REGISTRY_PATH),
        "contains_private_data": False,
    }


@app.get("/diagnostics/phase4", summary="Get Phase 4 Saved Benchmark Diagnostics")
def get_phase4_diagnostics():
    """Return read-only, aggregate Phase 4 benchmark/load-test results (zero private data)."""
    results_path = Path(__file__).resolve().parent.parent / "docs" / "phase4" / "results.json"
    if not results_path.is_file():
        raise HTTPException(status_code=404, detail="Phase 4 diagnostics artifact not available.")
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _processing_error("diagnostics", exc) from exc
    if not isinstance(raw, dict):
        raise HTTPException(status_code=500, detail="Malformed Phase 4 diagnostics artifact.")

    return {
        "source_artifact": "docs/phase4/results.json",
        "schema_version": raw.get("schema_version"),
        "generated_at_utc": raw.get("generated_at_utc"),
        "scope": raw.get("scope"),
        "environment": raw.get("environment"),
        "models": raw.get("models") or {},
        "comparison": raw.get("comparison"),
        "stages_after_ms": raw.get("stages_after_ms") or {},
        "load_test": raw.get("load_test"),
        "release_gate": raw.get("release_gate"),
        "limitations": list(raw.get("limitations") or []),
        "contains_private_data": False,
    }


@app.get("/categories/{category_id}/name", summary="Get Category Name")
async def get_category_name(category_id: int):
    """
    Get category name by ID.
    """
    id_to_name = config['categories']['id_to_name']
    
    if category_id not in id_to_name:
        raise HTTPException(
            status_code=404,
            detail=f"Category ID {category_id} not found."
        )
    
    return {
        "id": category_id,
        "name": id_to_name[category_id]
    }


# ============================================
# Error Handlers
# ============================================

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Report invalid fields without returning input résumés or job descriptions."""
    errors = [
        {key: error[key] for key in ("type", "loc", "msg")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, PayloadTooLargeError):
        return JSONResponse(
            status_code=413,
            content={"detail": str(exc)},
            headers={"X-Error-Code": "payload_too_large"},
        )
    error = _processing_error("request", exc)
    return JSONResponse(
        status_code=error.status_code, content={"detail": error.detail}, headers=error.headers
    )


# ============================================
# Run with: uvicorn api.main:app --host 0.0.0.0 --port 8000
# ============================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=config['api']['host'],
        port=config['api']['port'],
        reload=config['api'].get('debug', False)
    )
