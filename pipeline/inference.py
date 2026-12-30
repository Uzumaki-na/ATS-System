"""
Main Pipeline: TriadRank Inference Engine
Chains Model 3 (Extraction) → Model 2 (Category) → Model 1 (Scoring)
"""

import os
import torch
import logging
import warnings
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import asdict, dataclass
import time
from pathlib import Path

from models.cross_encoder import MultiHeadCrossEncoder
from models.category_encoder import CategoryEncoder
from models.extractor import ResumeExtractor, HardNegativeMiner, merge_extracted_skills
from data.loaders import load_inference_batch, clean_resume_text, validate_category
from config import config
from pipeline.scoring import Breakdown, Features, JobFeatures, ScoringPolicy, category_factor


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _resolve_artifact_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None

    p = Path(path)
    if p.is_absolute():
        return str(p)

    project_root = Path(__file__).resolve().parent.parent
    return str((project_root / p).resolve())


@dataclass
class CandidateResult:
    """Result for a single candidate after full pipeline processing."""
    candidate_id: str
    final_score: float
    raw_score: float
    label: str
    label_probabilities: Dict[str, float]
    category_match: bool
    category_predicted: str
    category_confidence: float
    skill_overlap: float
    keyword_overlap: float
    ner_skills: List[str] = None       # skills from SkillNer / NER extraction
    experience_years: float = 0        # extracted years of experience
    education: List = None             # extracted education entries
    processing_time: float = 0
    metadata: Dict = None
    features: Optional[Features] = None
    score_breakdown: Optional[Breakdown] = None

    def explanation_fields(self) -> dict:
        """Keep local and offline JSON exports aligned with the ranking response."""
        return {
            "penalty_factor": (self.metadata or {}).get("penalty_factor"),
            "score_breakdown": asdict(self.score_breakdown) if self.score_breakdown else None,
            "skill_coverage": self.features.skill_coverage if self.features else None,
            "matched_job_skills": self.features.matched_skills if self.features else [],
            "unmatched_job_skills": self.features.unmatched_skills if self.features else [],
        }


class TriadRankPipeline:
    """
    Main inference pipeline for ATS scoring and ranking.
    
    Flow:
    1. Model 3: Extract entities and select top-K candidates
    2. Model 2: Check category match and apply penalty
    3. Model 1: Score candidates with cross-encoder
    4. Combine scores and return ranked list
    """
    
    def __init__(
        self,
        model1_path: str = None,
        model2_path: str = None,
        model3_spacy_model: str = "en_core_web_sm",
        device: str = "cuda",
        top_k: int = 50,
        category_penalty: float = 0.5,
        verbose: bool = True,
        retrieval_k: Optional[int] = None,
        ranking_version: Optional[str] = None,
    ):
        """
        Initialize the pipeline with all three models.
        
        Args:
            model1_path: Path to Cross-Encoder weights
            model2_path: Path to Category Encoder weights
            model3_spacy_model: spaCy model for extraction
            device: Device to run models on ('cuda' or 'cpu')
            top_k: Default maximum number of final results
            retrieval_k: Override the configured fixed Tier 3 shortlist size
            category_penalty: Penalty factor for category mismatch
            verbose: Whether to log progress
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available; falling back to CPU")
            self.device = "cpu"
        else:
            self.device = device
        if top_k < 0:
            raise ValueError("top_k must be nonnegative")
        self.top_k = top_k
        inference = config.get("inference", {})
        self.retrieval_k = inference.get("retrieval_k") if retrieval_k is None else retrieval_k
        if self.retrieval_k is not None and self.retrieval_k < 1:
            raise ValueError("retrieval_k must be positive or null")
        self.category_penalty = category_penalty
        self.category_similarity = config.get('penalties', {}).get('category_similarity', {})
        self.verbose = verbose

        tier3_cfg = (config.get('inference', {}) or {}).get('tier3', {}) or {}
        self.tier3_use_skill_overlap = bool(tier3_cfg.get('use_skill_overlap', True))
        self.tier3_enable_custom_rules = bool(tier3_cfg.get('enable_custom_rules', True))

        self.policy = ScoringPolicy.from_config(inference)
        self.scoring_mode = inference.get("scoring", {}).get("mode", "weighted")
        if self.scoring_mode not in ("weighted", "coverage", "legacy"):
            raise ValueError(f"Unknown scoring mode: {self.scoring_mode}")

        raw_rv = (
            ranking_version
            if ranking_version is not None
            else os.environ.get("TRIADRANK_RANKING_VERSION")
            or inference.get("scoring", {}).get("ranking_version", "v2")
        )
        self.ranking_version = str(raw_rv).strip().lower()
        if self.ranking_version not in ("v1", "v2"):
            raise ValueError(f"Unknown ranking_version: {self.ranking_version!r} (expected 'v1' or 'v2')")
        self._v2_cfg = None
        if self.ranking_version == "v2":
            from scripts.phase5_quality.mitigation_v2 import candidate_v2_config
            self._v2_cfg = candidate_v2_config()
        
        # Get category mappings from config (fallback; may be overridden by checkpoint)
        self.id_to_name = config['categories']['id_to_name']
        self.name_to_id = config['categories']['name_to_id']

        # Cache tokenizers once per pipeline lifetime (I1)
        from transformers import AutoTokenizer
        self._cat_tokenizer = AutoTokenizer.from_pretrained(
            config['models']['category_encoder']['pretrained_model'],
            token=False,
        )
        self._cross_tokenizer = AutoTokenizer.from_pretrained(
            config['models']['cross_encoder']['pretrained_model'],
            token=False,
        )

        # Initialize models
        self._init_models(model1_path, model2_path, model3_spacy_model)

        logger.info(f"Pipeline initialized on device: {self.device}")

    def _get_category_penalty(self, pred_category: str, target_category: str) -> float:
        """Get penalty factor based on category similarity.

        Args:
            pred_category: Predicted category name
            target_category: Target job category name

        Returns:
            Penalty factor (1.0 = no penalty, lower = harsher penalty)
        """
        return category_factor(pred_category, target_category, self.category_similarity, self.category_penalty)
    
    def _load_checkpoint(
        self,
        path: Optional[str],
        loader,
        repo_env: str,
        cfg_key: str,
        label: str,
        ckpt_filename: str = "best_model.pt",
    ) -> Tuple[Any, bool]:
        """Load a trained checkpoint: local file → HuggingFace Hub fetch → fail-fast.

        A model server must never silently serve random untrained weights in
        production (the foot-gun this replaced logged a warning + from_config).
        Resolution order:
          1. Local file at `path` (resolved against project root) → load, trained=True.
          2. HuggingFace Hub: fetch `ckpt_filename` from repo `os.environ[repo_env]`
             (auth via HF_TOKEN, cache under HF_HOME) → load, trained=True.
          3. Random fallback ONLY if ALLOW_RANDOM_FALLBACK=1 (dev/offline) → trained=False.
          4. Otherwise raise FileNotFoundError so the container fails loudly.

        Returns (model, trained_flag). Raises on fetch failure unless #3 applies.
        """
        resolved = _resolve_artifact_path(path)
        if resolved and Path(resolved).exists():
            logger.info(f"{label}: loading local checkpoint → {resolved}")
            return loader(resolved, device=self.device), True

        allow_random = os.environ.get("ALLOW_RANDOM_FALLBACK", "0") == "1"
        if allow_random:
            from_config = (
                MultiHeadCrossEncoder.from_config
                if cfg_key == "cross_encoder"
                else CategoryEncoder.from_config
            )
            msg = (
                "%s checkpoint missing and ALLOW_RANDOM_FALLBACK=1 — using random "
                "UNTRAINED weights. Outputs will be noise."
            )
            logger.warning(msg, label)
            warnings.warn(msg % label, stacklevel=2)
            return from_config(config['models'][cfg_key]), False

        repo = os.environ.get(repo_env)
        if not repo:
            raise FileNotFoundError(
                f"{label} checkpoint not found at '{resolved or path}' and "
                f"{repo_env} env is not set. Provide a HuggingFace repo id "
                "(set HF_TOKEN if private), or set ALLOW_RANDOM_FALLBACK=1 for "
                "dev random weights."
            )
        token = os.environ.get("HF_TOKEN") or None
        cache = os.environ.get("HF_HOME") or None
        logger.info(f"{label}: fetching checkpoint from HuggingFace Hub → {repo}")
        from huggingface_hub import hf_hub_download
        try:
            ckpt_path = hf_hub_download(
                repo_id=repo, filename=ckpt_filename, token=token, cache_dir=cache
            )
        except Exception as e:
            raise FileNotFoundError(
                f"Failed to fetch {label} checkpoint from HF repo '{repo}': {e}"
            ) from e
        logger.info(f"{label}: downloaded → {ckpt_path}")
        return loader(ckpt_path, device=self.device), True

    def _init_models(
        self,
        model1_path: str,
        model2_path: str,
        spacy_model: str
    ):
        """Initialize and load all three models."""
        
        # Model 3: Entity Extractor (no training needed, uses spaCy)
        logger.info("Initializing Model 3: Entity Extractor...")
        resolved_spacy_model = _resolve_artifact_path(spacy_model)
        if resolved_spacy_model and Path(resolved_spacy_model).exists():
            spacy_model_to_load = resolved_spacy_model
        else:
            spacy_model_to_load = spacy_model
        skill_mode = config.get("inference", {}).get("tier3", {}).get("skill_extractor_mode", "regex")
        tier3_cfg = config.get("inference", {}).get("tier3", {})
        self.extractor = ResumeExtractor(
            spacy_model=spacy_model_to_load,
            enable_custom_rules=self.tier3_enable_custom_rules,
            skill_extractor_mode=skill_mode,
            use_gliner=tier3_cfg.get("use_gliner", False),
            gliner_model=tier3_cfg.get("gliner_model", "urchade/gliner_medium-v2.1"),
        )
        self.miner = HardNegativeMiner()
        logger.info("Model 3 initialized successfully")
        
        # Model 2: Category Encoder
        logger.info("Initializing Model 2: Category Encoder...")
        self.model2, m2_trained = self._load_checkpoint(
            model2_path,
            loader=CategoryEncoder.load,
            repo_env="CHECKPOINT_REPO_CATEGORY",
            cfg_key="category_encoder",
            label="Model 2 (category encoder)",
        )
        # B3: prefer the checkpoint's own label space over config['categories']
        # (which may have a different class count, e.g. 24 vs 25).
        if getattr(self.model2, 'id_to_name', None) is not None:
            self.id_to_name = self.model2.id_to_name
            self.name_to_id = self.model2.category_to_idx
            logger.info(
                f"B3: Using checkpoint label mapping ({len(self.id_to_name)} classes)"
            )
        self.model2.to(self.device)
        self.model2.eval()
        logger.info("Model 2 loaded successfully")
        
        # Model 1: Cross-Encoder
        logger.info("Initializing Model 1: Cross-Encoder...")
        self.model1, m1_trained = self._load_checkpoint(
            model1_path,
            loader=MultiHeadCrossEncoder.load,
            repo_env="CHECKPOINT_REPO_CROSS",
            cfg_key="cross_encoder",
            label="Model 1 (cross-encoder)",
        )
        self.model1.to(self.device)
        self.model1.eval()

        # Trained-weights flag: True only if BOTH learned models loaded real weights.
        # /health uses this to report degraded (and now 503) on a container that
        # fell back to random untrained weights — see api/main.py.
        self._models_trained = bool(m1_trained and m2_trained)
        if self._models_trained:
            logger.info("Model 1 loaded successfully — trained weights active")
        else:
            logger.warning(
                "Pipeline running on UNTRAINED random weights "
                "(ALLOW_RANDOM_FALLBACK=1). /health will report degraded."
            )
    
    _supports_stage_callback = True

    def rank_candidates(
        self,
        job_description: str,
        job_category: str,
        candidates: List[Dict[str, Any]],
        top_k: int = None,
        return_details: bool = False,
        stage_callback=None,
    ) -> List[CandidateResult]:
        """
        Rank candidates against a job description.
        
        Args:
            job_description: The job description text
            job_category: The category name (e.g., "Software Engineering")
            candidates: List of candidate dictionaries with 'id' and 'text'
            top_k: Final result limit. Never changes the candidates that reach scoring.
            return_details: Whether to include detailed metadata
            
        Returns:
            List of CandidateResult objects sorted by final_score
        """
        start_time = time.time()
        
        # Get target category ID
        normalized_job_category = validate_category(job_category)
        target_category_id = self.name_to_id.get(normalized_job_category)
        if target_category_id is None:
            raise ValueError(f"Unknown job category: {job_category}")
        
        limit = self.top_k if top_k is None else top_k
        if limit < 0:
            raise ValueError("top_k must be nonnegative")
        if not candidates or limit == 0:
            return []
        
        logger.info(f"Processing {len(candidates)} candidates...")
        
        # ============================================
        # TIER 3: Extraction & Top-K Selection
        # ============================================
        logger.info("Tier 3: Extracting entities and selecting top-K...")
        tier3_start = time.time()
        
        # Compute overlap scores for all candidates
        candidates_with_overlap = self._tier3_extraction(
            candidates, job_description
        )
        
        # Keep retrieval independent of how many results the caller requests.
        tier3_candidates = candidates_with_overlap[:self.retrieval_k]
        tier3_time = time.time() - tier3_start
        if stage_callback is not None:
            stage_callback("tier3_extract", tier3_time * 1000.0)
        
        logger.info(f"Tier 3: Selected {len(tier3_candidates)} candidates in {tier3_time:.2f}s")
        
        # ============================================
        # TIER 2: Category Validation
        # ============================================
        logger.info("Tier 2: Validating categories...")
        tier2_start = time.time()
        
        tier2_results = self._tier2_category_check(
            tier3_candidates, target_category_id
        )
        tier2_time = time.time() - tier2_start
        if stage_callback is not None:
            stage_callback("tier2_category", tier2_time * 1000.0)
        
        logger.info(f"Tier 2: Category validation complete in {tier2_time:.2f}s")
        
        # ============================================
        # TIER 1: Deep Scoring
        # ============================================
        logger.info("Tier 1: Cross-encoding for final scoring...")
        tier1_start = time.time()
        
        tier1_results = self._tier1_scoring(
            tier2_results, job_description
        )
        tier1_time = time.time() - tier1_start
        if stage_callback is not None:
            stage_callback("tier1_cross_encoder", tier1_time * 1000.0)
        
        logger.info(f"Tier 1: Scoring complete in {tier1_time:.2f}s")
        
        # ============================================
        # Combine and Rank
        # ============================================
        final_results = self._combine_and_rank(tier1_results)[:limit]
        
        # Legacy per-result field contains batch time. New clients use the response duration.
        total_time = time.time() - start_time
        for result in final_results:
            result.processing_time = total_time
        
        logger.info(f"Total pipeline time: {total_time:.2f}s")
        
        return final_results
    
    def _tier3_extraction(
        self,
        candidates: List[Dict[str, Any]],
        job_description: str
    ) -> List[Dict]:
        """
        Tier 3: Extract entities and compute skill/keyword overlap.
        
        Args:
            candidates: List of candidate dictionaries
            job_description: Job description text
            
        Returns:
            Candidates with overlap scores added
        """
        results = []

        job_skills = self.extractor.extract_skills_list(job_description) if self.tier3_use_skill_overlap else []
        ranking_version = getattr(self, "ranking_version", "v1")
        use_v2 = ranking_version == "v2" and self.tier3_use_skill_overlap
        if use_v2:
            from scripts.phase5_quality.mitigation_v2 import (
                candidate_v2_config,
                compute_candidate_features_v2,
                preprocess_resume_text_v2,
            )
            v2_cfg = getattr(self, "_v2_cfg", None) or candidate_v2_config()
            job = None
        else:
            v2_cfg = None
            job = JobFeatures(job_description, job_skills)

        for candidate in candidates:
            resume_text = candidate.get("text", "")
            candidate_id = candidate.get("id", "unknown")
            v2_audit = None
            if use_v2:
                proc_text, prep_meta = preprocess_resume_text_v2(resume_text, v2_cfg)
                extraction = self.extractor.extract(proc_text)
                resume_skills = merge_extracted_skills(extraction)
                features, audit = compute_candidate_features_v2(
                    resume_text=proc_text,
                    resume_skills=resume_skills,
                    job_description=job_description,
                    job_skills=job_skills,
                    extractor=self.extractor,
                    cfg=v2_cfg,
                    preprocess_meta=prep_meta,
                )
                v2_audit = {
                    "evidence_tier": audit.evidence_tier,
                    "evidence_factor": audit.evidence_factor,
                    "negated_skills_filtered": list(audit.negated_skills_filtered),
                    "augmented_resume_matches": list(audit.augmented_resume_matches),
                    "explicit_keyword_dump_detected": audit.explicit_keyword_dump_detected,
                    "demonstrated_jd_skills": list(audit.demonstrated_jd_skills),
                    "structured_preserved_jd_skills": list(audit.structured_preserved_jd_skills),
                    "uncorroborated_jd_skills": list(audit.uncorroborated_jd_skills),
                }
                model_text = proc_text
            else:
                extraction = self.extractor.extract(resume_text) if self.tier3_use_skill_overlap else {}
                resume_skills = merge_extracted_skills(extraction)
                features = job.compare(resume_text, resume_skills)
                model_text = resume_text

            row = {
                'id': candidate_id,
                'text': model_text,
                'skills': resume_skills,
                'extraction': extraction,
                'features': features,
                'keyword_overlap': features.keyword_overlap,
                'skill_overlap': features.skill_overlap,
                'combined_score': self.policy.retrieval_score(features, self.scoring_mode)
            }
            if v2_audit is not None:
                row['v2_audit'] = v2_audit
            results.append(row)
        
        # Sort by combined score (descending)
        results.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return results
    
    def _tier2_category_check(
        self,
        candidates: List[Dict],
        target_category_id: int
    ) -> List[Dict]:
        """
        Tier 2: Check if candidate resumes match job category.
        
        Args:
            candidates: Candidates from Tier 3
            target_category_id: Target job category ID
            
        Returns:
            Candidates with category predictions and penalties
        """
        if not candidates:
            return []

        batch_size = max(1, int(config["inference"].get("batch_size", 32)))
        for start in range(0, len(candidates), batch_size):
            self._classify_batch(candidates[start:start + batch_size], target_category_id)
        return candidates

    def _classify_batch(self, candidates: List[Dict], target_category_id: int) -> None:
        """Attach category predictions in place without tokenizing an unlimited pool at once."""
        tokenizer = self._cat_tokenizer   # I1: cached once in __init__
        max_seq_length = config['models']['category_encoder'].get('max_seq_length', 256)

        resume_texts = [clean_resume_text(c.get('text', '')) for c in candidates]
        encoding = tokenizer(
            resume_texts,
            truncation=True,
            max_length=max_seq_length,
            padding=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        with torch.no_grad():
            predictions = self.model2.predict(input_ids, attention_mask)

        for idx, candidate in enumerate(candidates):
            pred_category_id = predictions['predicted_class'][idx].item()
            confidence = predictions['confidence'][idx].item()
            pred_category_name = self.id_to_name[pred_category_id]

            is_match = pred_category_id == target_category_id
            if is_match:
                penalty_factor = 1.0
            else:
                target_name = self.id_to_name.get(target_category_id, "")
                penalty_factor = self._get_category_penalty(pred_category_name, target_name)

            probs = predictions['probabilities'][idx]
            candidate['category'] = {
                'predicted_id': pred_category_id,
                'predicted_name': pred_category_name,
                'target_id': target_category_id,
                'is_match': is_match,
                'confidence': confidence,
                'penalty_factor': penalty_factor,
                'probabilities': {
                    self.id_to_name[i]: float(probs[i])
                    for i in range(probs.shape[0])
                }
            }

    def _tier1_scoring(
        self,
        candidates: List[Dict],
        job_description: str
    ) -> List[Dict]:
        """
        Tier 1: Deep scoring with Cross-Encoder.
        
        Args:
            candidates: Candidates from Tier 2
            job_description: Job description text
            
        Returns:
            Candidates with raw scores and labels
        """
        if not candidates:
            return []

        resume_texts = [c.get('text', '') for c in candidates]
        max_seq_length = config['models']['cross_encoder'].get('max_seq_length', 512)
        base_batch_size = int(config.get('inference', {}).get('batch_size', 32) or 32)
        base_batch_size = max(1, base_batch_size)

        label_map = {0: 'Bad Fit', 1: 'Potential Fit', 2: 'Good Fit'}

        start_idx = 0
        current_batch_size = min(base_batch_size, len(candidates))

        while start_idx < len(candidates):
            bs = min(current_batch_size, len(candidates) - start_idx)

            while True:
                try:
                    batch = load_inference_batch(
                        resumes=resume_texts[start_idx:start_idx + bs],
                        job_description=job_description,
                        tokenizer_name=config['models']['cross_encoder']['pretrained_model'],
                        max_seq_length=max_seq_length,
                        tokenizer=self._cross_tokenizer  # I1: cached once in __init__
                    )

                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    token_type_ids = batch.get('token_type_ids', None)
                    if token_type_ids is not None:
                        token_type_ids = token_type_ids.to(self.device)

                    with torch.no_grad():
                        predictions = self.model1.predict(input_ids, attention_mask, token_type_ids=token_type_ids)

                    for local_idx, candidate in enumerate(candidates[start_idx:start_idx + bs]):
                        raw_score = predictions['score'][local_idx].item()
                        pred_class = predictions['predicted_class'][local_idx].item()
                        probs = predictions['probabilities'][local_idx].cpu().numpy()

                        penalty_factor = candidate['category']['penalty_factor']
                        breakdown = self.policy.explain(
                            candidate["features"], penalty_factor, raw_score, self.scoring_mode
                        )
                        candidate['scoring'] = {
                            'raw_score': raw_score,
                            'final_score': breakdown.total,
                            'score_breakdown': breakdown,
                            'predicted_class': pred_class,
                            'label': label_map[pred_class],
                            'label_probabilities': {
                                label_map[i]: float(probs[i]) for i in range(len(probs))
                            },
                            'confidence': float(probs[pred_class])
                        }

                    del batch, input_ids, attention_mask, token_type_ids, predictions
                    break
                except RuntimeError as e:
                    is_cuda_oom = (
                        isinstance(e, RuntimeError)
                        and 'out of memory' in str(e).lower()
                        and self.device.startswith('cuda')
                        and torch.cuda.is_available()
                    )
                    if is_cuda_oom and bs > 1:
                        torch.cuda.empty_cache()
                        bs = max(1, bs // 2)
                        current_batch_size = bs
                        logger.warning(
                            f"CUDA OOM during Tier 1 scoring; retrying with batch_size={bs}"
                        )
                        continue
                    raise

            start_idx += bs

        return candidates
    
    def _combine_and_rank(self, candidates: List[Dict]) -> List[CandidateResult]:
        """
        Combine all results and create final ranked list.
        
        Args:
            candidates: Candidates from Tier 1
            
        Returns:
            Sorted list of CandidateResult objects
        """
        results = []
        
        for candidate in candidates:
            scoring = candidate['scoring']
            category = candidate['category']
            extraction = candidate.get('extraction', {})

            meta = {
                'penalty_factor': category['penalty_factor'],
                'experience_years': extraction.get('experience_years', 0),
                'ranking_version': getattr(self, "ranking_version", "v1"),
            }
            if 'v2_audit' in candidate:
                meta.update(candidate['v2_audit'])
            result = CandidateResult(
                candidate_id=candidate['id'],
                final_score=scoring['final_score'],
                raw_score=scoring['raw_score'],
                label=scoring['label'],
                label_probabilities=scoring['label_probabilities'],
                category_match=category['is_match'],
                category_predicted=category['predicted_name'],
                category_confidence=category['confidence'],
                skill_overlap=candidate.get('skill_overlap', 0),
                keyword_overlap=candidate.get('keyword_overlap', 0),
                ner_skills=candidate['skills'],
                features=candidate['features'],
                score_breakdown=scoring['score_breakdown'],
                experience_years=extraction.get('experience_years', 0) or 0,
                education=extraction.get('education', []) or [],
                processing_time=0,
                metadata=meta,
            )
            
            results.append(result)
        
        # Sort by final score (descending)
        results.sort(key=lambda x: x.final_score, reverse=True)
        
        return results
    
    def rank_single(
        self,
        resume_text: str,
        job_description: str,
        job_category: str
    ) -> CandidateResult:
        """
        Rank a single resume against a job description.
        
        Args:
            resume_text: Resume text content
            job_description: Job description text
            job_category: Target job category name
            
        Returns:
            CandidateResult for this single candidate
        """
        candidates = [{'id': 'single', 'text': resume_text}]
        results = self.rank_candidates(job_description, job_category, candidates, top_k=1)
        
        return results[0]
