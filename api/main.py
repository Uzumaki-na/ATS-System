"""
FastAPI Application for TriadRank ATS
REST API for resume ranking and scoring.
"""

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from collections import defaultdict, deque
from enum import Enum
from contextlib import asynccontextmanager
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import os

from pipeline.inference import TriadRankPipeline, CandidateResult
from config import config
from data.pdf_processing import PDFTextExtractor, PDFProcessingConfig


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Global pipeline instance
pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global pipeline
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
        logger.error(f"Failed to initialize pipeline: {e}")
        pipeline = None
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down TriadRank ATS API...")


# Create FastAPI app
app = FastAPI(
    title="TriadRank ATS API",
    description="3-Tier Resume Scoring and Ranking System",
    version="1.1.1",
    lifespan=lifespan
)

# Upload & rate-limit guards (configurable via env vars; 0 disables rate limit)
MAX_PDF_FILES = int(os.environ.get("MAX_PDF_FILES", "20"))
MAX_PDF_BYTES = int(os.environ.get("MAX_PDF_BYTES", str(10 * 1024 * 1024)))  # 10 MB/file
RATE_LIMIT_PER_MINUTE = int(
    os.environ.get("RATE_LIMIT_PER_MINUTE", str(config.get("api", {}).get("rate_limit", 100)))
)
_RATE_LIMITED_PATHS = {"/rank", "/rank/single", "/rank/pdf", "/extract"}
_rate_buckets: Dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if RATE_LIMIT_PER_MINUTE > 0 and request.url.path in _RATE_LIMITED_PATHS:
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window_start = now - 60.0
        with _rate_lock:
            bucket = _rate_buckets[client_ip]
            while bucket and bucket[0] < window_start:
                bucket.popleft()
            if len(bucket) >= RATE_LIMIT_PER_MINUTE:
                return JSONResponse(
                    status_code=429,
                    content={"detail": f"Rate limit exceeded ({RATE_LIMIT_PER_MINUTE}/min)."},
                )
            bucket.append(now)
    return await call_next(request)

# CORS middleware — never pair allow_credentials=True with wildcard origin "*"
_cors_origins = config['api'].get('cors_origins', ["*"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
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


class CandidateInput(BaseModel):
    """Input candidate for ranking."""
    id: str = Field(..., description="Unique candidate identifier")
    text: str = Field(..., description="Resume text content")


class RankRequest(BaseModel):
    """Request body for ranking candidates."""
    job_description: str = Field(..., description="Job description text")
    job_category: JobCategory = Field(..., description="Target job category")
    candidates: List[CandidateInput] = Field(..., description="List of candidates to rank")
    top_k: Optional[int] = Field(None, description="Number of top candidates to return")


class SingleRankRequest(BaseModel):
    """JSON body for single-candidate ranking."""
    candidate_text: str = Field(..., description="Resume text content")
    job_description: str = Field(..., description="Job description text")
    job_category: JobCategory = Field(..., description="Target job category")


class ExtractRequest(BaseModel):
    """JSON body for entity extraction."""
    resume_text: str = Field(..., description="Resume text content")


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
    processing_time: float


class RankResponse(BaseModel):
    """Response body for ranking operation."""
    job_id: str
    job_category: str
    total_candidates: int
    returned_candidates: int
    processing_time_seconds: float
    results: List[CandidateOutput]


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
        "version": "1.1.1",
        "docs": "/docs"
    }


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


@app.post("/rank", response_model=RankResponse, summary="Rank Candidates")
async def rank_candidates(request: RankRequest):
    """
    Rank candidates against a job description.
    
    This endpoint processes resumes through the 3-tier system:
    1. Tier 3: Entity extraction and skill-based filtering
    2. Tier 2: Category validation with penalty logic
    3. Tier 1: Deep cross-encoding for final scoring
    """
    global pipeline
    
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized. Please check /health endpoint."
        )
    
    import time
    start_time = time.time()
    
    # Generate job ID
    job_id = str(uuid.uuid4())
    
    try:
        # Convert candidates to pipeline format
        candidates_data = [
            {"id": c.id, "text": c.text}
            for c in request.candidates
        ]
        
        # Respect explicit top_k=0 instead of falling back via falsy `or`.
        top_k = request.top_k if request.top_k is not None else config['inference']['top_k']
        
        # Run pipeline
        results = pipeline.rank_candidates(
            job_description=request.job_description,
            job_category=request.job_category.value,
            candidates=candidates_data,
            top_k=top_k
        )
        
        # Convert to output format
        output_results = []
        for rank, result in enumerate(results, 1):
            output = CandidateOutput(
                rank=rank,
                candidate_id=result.candidate_id,
                final_score=round(result.final_score, 4),
                raw_score=round(result.raw_score, 4),
                label=result.label,
                label_probabilities=LabelProbability(
                    good_fit=result.label_probabilities.get('Good Fit', 0),
                    potential_fit=result.label_probabilities.get('Potential Fit', 0),
                    bad_fit=result.label_probabilities.get('Bad Fit', 0)
                ),
                category=CategoryResult(
                    predicted=result.category_predicted,
                    match=result.category_match,
                    confidence=round(result.category_confidence, 4)
                ),
                penalty_factor=round(float((result.metadata or {}).get('penalty_factor', 1.0)), 4),
                skill_overlap=round(result.skill_overlap, 4),
                keyword_overlap=round(result.keyword_overlap, 4),
                skills=result.ner_skills or [],
                experience_years=result.experience_years or 0,
                education=[e.get('raw', '') for e in (result.education or [])],
                processing_time=round(result.processing_time, 4),
            )
            output_results.append(output)
        
        processing_time = time.time() - start_time
        
        return RankResponse(
            job_id=job_id,
            job_category=request.job_category.value,
            total_candidates=len(request.candidates),
            returned_candidates=len(results),
            processing_time_seconds=round(processing_time, 4),
            results=output_results
        )
    
    except Exception as e:
        logger.error(f"Error processing ranking request: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.post("/rank/single", summary="Rank Single Candidate")
async def rank_single(request: SingleRankRequest):
    """
    Rank a single candidate against a job description (JSON body).
    """
    global pipeline
    
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized."
        )
    
    try:
        result = pipeline.rank_single(
            resume_text=request.candidate_text,
            job_description=request.job_description,
            job_category=request.job_category.value
        )
        
        return {
            "candidate_id": result.candidate_id,
            "final_score": round(result.final_score, 4),
            "raw_score": round(result.raw_score, 4),
            "label": result.label,
            "label_probabilities": result.label_probabilities,
            "category_match": result.category_match,
            "category_predicted": result.category_predicted,
            "penalty_factor": round(float((result.metadata or {}).get('penalty_factor', 1.0)), 4),
            "skill_overlap": round(result.skill_overlap, 4),
            "keyword_overlap": round(result.keyword_overlap, 4),
            "skills": result.ner_skills or [],
            "experience_years": result.experience_years or 0,
            "education": [e.get('raw', '') for e in (result.education or [])]
        }
    
    except Exception as e:
        logger.error(f"Error in single ranking: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.post("/rank/pdf", summary="Rank Candidates from PDF Uploads")
async def rank_pdfs(
    job_description: str = Form(..., description="Job description text"),
    job_category: JobCategory = Form(..., description="Target job category"),
    files: List[UploadFile] = File(..., description="PDF resume files to rank"),
    top_k: Optional[int] = Form(None, description="Number of top candidates to return"),
):
    """
    Upload PDF resumes and rank them against a job description.

    Accepts one or more PDF files, extracts text from each, then runs
    the full 3-tier ranking pipeline. Returns scores, labels, extracted
    skills, experience years, and education entries per candidate.
    """
    global pipeline

    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")

    if not files:
        raise HTTPException(status_code=400, detail="No PDF files provided.")

    if len(files) > MAX_PDF_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Too many files ({len(files)}). Maximum allowed is {MAX_PDF_FILES}.",
        )

    import time
    start_time = time.time()
    job_id = str(uuid.uuid4())

    # Extract text from each uploaded PDF
    pdf_config = PDFProcessingConfig(cache_enabled=False)
    extractor = PDFTextExtractor(pdf_config)
    candidates_data = []
    errors = []

    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            errors.append(f"Skipped non-PDF file: {f.filename}")
            continue

        try:
            contents = await f.read()
            if not contents:
                errors.append(f"Empty file: {f.filename}")
                continue
            if len(contents) > MAX_PDF_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File {f.filename} exceeds maximum size of {MAX_PDF_BYTES // (1024 * 1024)} MB.",
                )

            suffix = Path(f.filename).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(contents)
                tmp_path = tmp.name

            try:
                raw_text = extractor.extract(tmp_path)
            finally:
                os.unlink(tmp_path)

            if not raw_text or len(raw_text.strip()) < pdf_config.min_text_length:
                errors.append(f"Low text extraction from: {f.filename}")
                continue

            from data.loaders import clean_resume_text
            cleaned = clean_resume_text(raw_text)
            candidates_data.append({"id": f.filename, "text": cleaned})
        except HTTPException:
            raise
        except Exception as e:
            errors.append(f"Failed to process {f.filename}: {str(e)}")

    if not candidates_data:
        detail = "No valid PDFs could be processed."
        if errors:
            detail += f" Errors: {'; '.join(errors)}"
        raise HTTPException(status_code=400, detail=detail)

    try:
        effective_top_k = top_k if top_k is not None else config['inference']['top_k']
        results = pipeline.rank_candidates(
            job_description=job_description,
            job_category=job_category.value,
            candidates=candidates_data,
            top_k=effective_top_k,
        )

        output_results = []
        for rank, result in enumerate(results, 1):
            output_results.append(CandidateOutput(
                rank=rank,
                candidate_id=result.candidate_id,
                final_score=round(result.final_score, 4),
                raw_score=round(result.raw_score, 4),
                label=result.label,
                label_probabilities=LabelProbability(
                    good_fit=result.label_probabilities.get('Good Fit', 0),
                    potential_fit=result.label_probabilities.get('Potential Fit', 0),
                    bad_fit=result.label_probabilities.get('Bad Fit', 0),
                ),
                category=CategoryResult(
                    predicted=result.category_predicted,
                    match=result.category_match,
                    confidence=round(result.category_confidence, 4),
                ),
                penalty_factor=round(float((result.metadata or {}).get('penalty_factor', 1.0)), 4),
                skill_overlap=round(result.skill_overlap, 4),
                keyword_overlap=round(result.keyword_overlap, 4),
                skills=result.ner_skills or [],
                experience_years=result.experience_years or 0,
                education=[e.get('raw', '') for e in (result.education or [])],
                processing_time=round(result.processing_time, 4),
            ))

        processing_time = time.time() - start_time
        return RankResponse(
            job_id=job_id,
            job_category=job_category.value,
            total_candidates=len(candidates_data),
            returned_candidates=len(results),
            processing_time_seconds=round(processing_time, 4),
            results=output_results,
        )
    except Exception as e:
        logger.error(f"Error processing PDF ranking request: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/extract", summary="Extract Entities from Resume")
async def extract_entities(request: ExtractRequest):
    """
    Extract entities (skills, experience, education) from a resume (JSON body).
    """
    global pipeline
    
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized."
        )
    
    try:
        extraction = pipeline.extractor.extract(request.resume_text)
        return extraction
    
    except Exception as e:
        logger.error(f"Error extracting entities: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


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

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred."}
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
