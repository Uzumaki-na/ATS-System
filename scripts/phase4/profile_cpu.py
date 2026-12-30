"""Reproducible CPU profiler for TriadRank ATS (baseline & after comparison).

Measures:
  1. PDF upload parsing latency (synthetic multi-page PDFs + optional real PDF dir, aggregate only)
  2. Full TriadRankPipeline stage timings (Tier 3, Tier 2, Tier 1, evidence build, total)
  3. Micro-breakdown inside Tier 3 (spaCy nlp vs SkillTrie vs regex) and evidence build
  4. Optional Tier 1 batch-size comparison on CPU (read-only measurement)
  5. Deterministic parity digest (scores, labels, IDs/order, page evidence hashes)

Never writes raw resume text, JD text, or filenames into output JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase4.common import (
    build_minimal_pdf,
    collect_environment_metadata,
    load_json_strict,
    partial_sha256_16,
    sha256_file,
    summarize_samples,
    utc_now_iso,
    write_json_atomic,
)


def _synthetic_pdf_payloads(count: int = 8) -> List[bytes]:
    """Generate deterministic multi-page synthetic resume PDFs."""
    payloads: List[bytes] = []
    roles = [
        ("Senior Backend Engineer", ["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "Kubernetes", "AWS"]),
        ("Data Scientist", ["Python", "PyTorch", "SQL", "scikit-learn", "Spark", "Airflow", "GCP"]),
        ("Frontend Engineer", ["TypeScript", "React", "Next.js", "CSS", "Playwright", "Node.js", "GraphQL"]),
        ("DevOps Engineer", ["Terraform", "Kubernetes", "Docker", "Linux", "Prometheus", "Grafana", "CI/CD"]),
    ]
    for idx in range(count):
        role, skills = roles[idx % len(roles)]
        page1 = [
            f"Synthetic Candidate {idx + 1}",
            f"Role: {role}",
            f"Summary: Experienced {role} with {4 + (idx % 6)} years building production software systems.",
            "Skills: " + ", ".join(skills) + ", Git, Agile, REST APIs, Testing.",
            "Experience:",
            f"- {role}, Example Corp (2021 - Present): Designed, built, and deployed scalable services using {skills[0]} and {skills[1]}.",
            f"- Software Engineer, Sample Systems (2018 - 2021): Maintained APIs, databases, and automated CI/CD pipelines with {skills[2]}.",
        ]
        page2 = [
            "Projects and Operations:",
            f"- Migrated legacy workload to {skills[4]} improving reliability and lowering latency across production clusters.",
            f"- Implemented monitoring dashboards, integration test suites, and runbooks covering {skills[3]} and {skills[5]}.",
            "Additional Technical Notes:",
            "Collaborated across product, security, and platform teams to deliver measurable reliability improvements.",
            "Authored architecture decision records, database migration guides, and incident postmortems.",
            "Education: B.S. in Computer Science, Example State University (2018).",
        ]
        # Repeat a few realistic bullet lines to mimic real 2-page PDF density
        page2.extend([
            f"- Automated deployment validation and regression checks for service group {j} using {skills[j % len(skills)]}."
            for j in range(12)
        ])
        payloads.append(build_minimal_pdf([page1, page2]))
    return payloads


def _profile_pdf_parsing(
    warmup: int,
    reps: int,
    synthetic_count: int,
    real_pdf_dir: Optional[Path],
    real_pdf_limit: int,
    mode: str,
) -> Dict[str, Any]:
    from data.loaders import clean_pdf_text
    from data.pdf_processing import PDFProcessingConfig, PDFTextExtractor

    extractor = PDFTextExtractor(PDFProcessingConfig(cache_enabled=False))
    synth_pdfs = _synthetic_pdf_payloads(synthetic_count)

    def _run_one_stream(data: bytes) -> Tuple[str, List[Dict[str, Any]]]:
        stream = io.BytesIO(data)
        if mode == "auto" and hasattr(extractor, "extract_text_and_pages_stream"):
            raw_text, raw_pages = extractor.extract_text_and_pages_stream(stream)
            text = clean_pdf_text(raw_text)
            pages = [
                {"page": entry["page"], "text": clean_pdf_text(entry.get("text", ""))}
                for entry in raw_pages
            ]
            pages = [p for p in pages if p["text"]]
            return text, pages
        # Legacy two-pass baseline path
        text = clean_pdf_text(extractor.extract_stream(stream))
        pages = []
        raw_pages = extractor.extract_pages_stream(stream)
        for entry in raw_pages:
            cleaned = clean_pdf_text(entry.get("text", ""))
            if cleaned:
                pages.append({"page": entry["page"], "text": cleaned})
        return text, pages

    def _benchmark_buffers(buffers: List[bytes]) -> Tuple[Dict[str, Any], str]:
        for _ in range(warmup):
            for buf in buffers:
                _run_one_stream(buf)
        batch_times: List[float] = []
        per_doc_times: List[float] = []
        digest = hashlib.sha256()
        last_pages_count = 0
        for rep in range(reps):
            b_start = time.perf_counter()
            for buf in buffers:
                d_start = time.perf_counter()
                text, pages = _run_one_stream(buf)
                per_doc_times.append((time.perf_counter() - d_start) * 1000.0)
                if rep == 0:
                    last_pages_count += len(pages)
                    digest.update(text.encode("utf-8"))
                    digest.update(b"|")
                    for p in pages:
                        digest.update(f"{p['page']}:{p['text']}".encode("utf-8"))
            batch_times.append((time.perf_counter() - b_start) * 1000.0)
        return {
            "docs_per_batch": len(buffers),
            "total_pages_per_batch": last_pages_count,
            "batch_ms": summarize_samples(batch_times),
            "per_doc_ms": summarize_samples(per_doc_times),
            "throughput_docs_per_sec": round(
                len(buffers) / (sum(batch_times) / len(batch_times) / 1000.0), 3
            )
            if batch_times and sum(batch_times) > 0
            else 0.0,
        }, digest.hexdigest()

    method_used = (
        "single_pass"
        if mode == "auto" and hasattr(extractor, "extract_text_and_pages_stream")
        else "two_pass_legacy"
    )
    synth_metrics, synth_digest = _benchmark_buffers(synth_pdfs)
    result: Dict[str, Any] = {
        "mode": method_used,
        "extraction_method": extractor.config.extraction_method,
        "warmup": warmup,
        "repetitions": reps,
        "synthetic": synth_metrics,
        "synthetic_parity_sha256": synth_digest,
    }

    if real_pdf_dir and real_pdf_dir.is_dir():
        real_paths = sorted(real_pdf_dir.rglob("*.pdf"))[:real_pdf_limit]
        real_buffers = [p.read_bytes() for p in real_paths]
        if real_buffers:
            real_metrics, real_digest = _benchmark_buffers(real_buffers)
            result["real_local_aggregate"] = {
                **real_metrics,
                "source_count": len(real_buffers),
                "contains_filenames_or_text": False,
            }
            result["real_parity_sha256"] = real_digest

    return result


def _profile_pipeline(
    benchmark_path: Path,
    warmup: int,
    reps: int,
    top_k: int,
    max_queries: int,
    threads: int,
    sweep_batch_sizes: Optional[List[int]] = None,
) -> Dict[str, Any]:
    import torch
    from config import config
    from pipeline.evidence import build_candidate_evidence, build_jd_evidence
    from pipeline.inference import TriadRankPipeline
    from pipeline.scoring import keywords as extract_keywords

    torch.set_num_threads(threads)
    bench = load_json_strict(benchmark_path)
    queries = list(bench.get("queries", []))[:max_queries]

    t_load = time.perf_counter()
    engine = TriadRankPipeline(
        model1_path=config["models"]["cross_encoder"].get("save_path"),
        model2_path=config["models"]["category_encoder"].get("save_path"),
        model3_spacy_model=config["models"]["extractor"].get("spacy_model", "en_core_web_sm"),
        device="cpu",
        top_k=config["inference"]["top_k"],
        category_penalty=config["penalties"]["category_mismatch"],
        verbose=False,
    )
    load_ms = (time.perf_counter() - t_load) * 1000.0

    def _run_query_timed(q: Dict[str, Any], include_subprofile: bool = False) -> Tuple[Dict[str, float], Dict[str, Any]]:
        jd = q["job_description"]
        cat = q["job_category"]
        candidates = [
            {"id": c["candidate_id"], "text": c["resume_text"]}
            for c in q["candidates"]
        ]
        cand_by_id = {c["id"]: c for c in candidates}

        t0 = time.perf_counter()
        # Run pipeline stages individually to measure exact stage costs without changing behavior
        target_category_id = engine.name_to_id[cat]

        t3_start = time.perf_counter()
        if include_subprofile:
            spacy_ms = 0.0
            trie_ms = 0.0
            rest_ms = 0.0
            orig_nlp = engine.extractor.nlp
            orig_trie = getattr(engine.extractor, "_extract_skills_trie", None)

            def _timed_nlp(text):
                nonlocal spacy_ms
                s = time.perf_counter()
                out = orig_nlp(text)
                spacy_ms += (time.perf_counter() - s) * 1000.0
                return out

            def _timed_trie(text, res):
                nonlocal trie_ms
                s = time.perf_counter()
                out = orig_trie(text, res)
                trie_ms += (time.perf_counter() - s) * 1000.0
                return out

            engine.extractor.nlp = _timed_nlp
            if orig_trie is not None:
                engine.extractor._extract_skills_trie = _timed_trie
            try:
                t3_all = engine._tier3_extraction(candidates, jd)
            finally:
                engine.extractor.nlp = orig_nlp
                if orig_trie is not None:
                    engine.extractor._extract_skills_trie = orig_trie
            t3_ms = (time.perf_counter() - t3_start) * 1000.0
            rest_ms = max(0.0, t3_ms - spacy_ms - trie_ms)
        else:
            spacy_ms = trie_ms = rest_ms = 0.0
            t3_all = engine._tier3_extraction(candidates, jd)
            t3_ms = (time.perf_counter() - t3_start) * 1000.0

        t3_short = t3_all[:engine.retrieval_k]

        t2_start = time.perf_counter()
        t2_res = engine._tier2_category_check(t3_short, target_category_id)
        t2_ms = (time.perf_counter() - t2_start) * 1000.0

        t1_start = time.perf_counter()
        t1_res = engine._tier1_scoring(t2_res, jd)
        t1_ms = (time.perf_counter() - t1_start) * 1000.0

        ranked = engine._combine_and_rank(t1_res)[:top_k]
        pipeline_ms = (time.perf_counter() - t0) * 1000.0

        # Evidence build (matches api/main.py _rank_batch)
        ev_start = time.perf_counter()
        job_skills: List[str] = []
        for r in ranked:
            feats = getattr(r, "features", None)
            if feats is not None:
                comb = list(feats.matched_skills or []) + list(feats.unmatched_skills or [])
                if comb:
                    job_skills = comb
                    break
        jd_ev_start = time.perf_counter()
        jd_evidence = build_jd_evidence(
            jd,
            job_skills,
            extractor=engine.extractor,
            scoring_mode=engine.scoring_mode,
        )
        jd_ev_ms = (time.perf_counter() - jd_ev_start) * 1000.0
        job_kw = extract_keywords(jd)
        cand_ev_ms_start = time.perf_counter()
        ev_rows = []
        for r in ranked:
            cand_entry = cand_by_id.get(r.candidate_id, {})
            feats = getattr(r, "features", None)
            ev_kwargs: Dict[str, Any] = {
                "resume_text": cand_entry.get("text", ""),
                "jd_evidence": jd_evidence,
                "extractor": engine.extractor,
                "score_breakdown": getattr(r, "score_breakdown", None),
                "category_predicted": r.category_predicted,
                "category_target": cat,
                "category_confidence": r.category_confidence,
                "category_factor": float((r.metadata or {}).get("penalty_factor", 1.0)),
                "job_keywords": job_kw,
                "matched_job_skills": feats.matched_skills if feats else [],
                "pages": cand_entry.get("pages"),
                "experience_years": r.experience_years or 0,
                "education": r.education or [],
            }
            ev_rows.append(build_candidate_evidence(**ev_kwargs))
        cand_ev_ms = (time.perf_counter() - cand_ev_ms_start) * 1000.0
        ev_ms = (time.perf_counter() - ev_start) * 1000.0
        total_ms = pipeline_ms + ev_ms

        timings = {
            "tier3_ms": t3_ms,
            "tier3_spacy_ms": spacy_ms,
            "tier3_trie_ms": trie_ms,
            "tier3_other_ms": rest_ms,
            "tier2_ms": t2_ms,
            "tier1_ms": t1_ms,
            "pipeline_ms": pipeline_ms,
            "jd_evidence_ms": jd_ev_ms,
            "cand_evidence_ms": cand_ev_ms,
            "evidence_ms": ev_ms,
            "total_ms": total_ms,
        }
        parity_entry = {
            "query_id": q["query_id"],
            "results": [
                {
                    "id": r.candidate_id,
                    "final_score": round(r.final_score, 6),
                    "raw_score": round(r.raw_score, 6),
                    "label": r.label,
                    "category": r.category_predicted,
                    "skills_count": len(r.ner_skills or []),
                    "exp_years": r.experience_years,
                }
                for r in ranked
            ],
            "jd_req_count": len(jd_evidence.get("requirements", [])),
            "ev_digest": hashlib.sha256(
                json.dumps(
                    [
                        [
                            (req["requirement_id"], req["status"], req["match_type"], len(req["excerpts"]))
                            for req in ev.get("requirements", [])
                        ]
                        for ev in ev_rows
                    ],
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:16],
        }
        return timings, parity_entry

    # Warmup
    for _ in range(warmup):
        if queries:
            _run_query_timed(queries[0], include_subprofile=False)

    stage_samples: Dict[str, List[float]] = {
        k: []
        for k in (
            "tier3_ms",
            "tier3_spacy_ms",
            "tier3_trie_ms",
            "tier3_other_ms",
            "tier2_ms",
            "tier1_ms",
            "pipeline_ms",
            "jd_evidence_ms",
            "cand_evidence_ms",
            "evidence_ms",
            "total_ms",
        )
    }
    parity_entries: List[Dict[str, Any]] = []
    for rep in range(reps):
        for q in queries:
            timings, parity = _run_query_timed(q, include_subprofile=True)
            for k, v in timings.items():
                stage_samples[k].append(v)
            if rep == 0:
                parity_entries.append(parity)

    # Also measure end-to-end production rank_candidates calls (uninstrumented)
    prod_ms: List[float] = []
    for rep in range(reps):
        for q in queries:
            candidates = [
                {"id": c["candidate_id"], "text": c["resume_text"]}
                for c in q["candidates"]
            ]
            s = time.perf_counter()
            engine.rank_candidates(
                job_description=q["job_description"],
                job_category=q["job_category"],
                candidates=candidates,
                top_k=top_k,
            )
            prod_ms.append((time.perf_counter() - s) * 1000.0)

    # Optional read-only batch size sweep on Tier 1 CPU
    batch_sweep: Dict[str, Any] = {}
    if sweep_batch_sizes and queries:
        orig_bs = config["inference"]["batch_size"]
        q0 = queries[0]
        candidates0 = [{"id": c["candidate_id"], "text": c["resume_text"]} for c in q0["candidates"]]
        t3_base = engine._tier3_extraction(candidates0, q0["job_description"])[:engine.retrieval_k]
        t2_base = engine._tier2_category_check(t3_base, engine.name_to_id[q0["job_category"]])
        try:
            for bs in sweep_batch_sizes:
                config["inference"]["batch_size"] = bs
                # Warmup 1
                engine._tier1_scoring([dict(c) for c in t2_base], q0["job_description"])
                samples = []
                for _ in range(max(1, reps)):
                    s = time.perf_counter()
                    engine._tier1_scoring([dict(c) for c in t2_base], q0["job_description"])
                    samples.append((time.perf_counter() - s) * 1000.0)
                batch_sweep[str(bs)] = summarize_samples(samples)
        finally:
            config["inference"]["batch_size"] = orig_bs

    parity_digest = hashlib.sha256(
        json.dumps(parity_entries, sort_keys=True).encode("utf-8")
    ).hexdigest()

    ckpts: Dict[str, Any] = {}
    for role in ("cross_encoder", "category_encoder"):
        rel = config["models"][role]["save_path"]
        p = PROJECT_ROOT / rel
        if p.is_file():
            ckpts[role] = {
                "path": rel,
                "size_bytes": p.stat().st_size,
                "partial_sha256_16": partial_sha256_16(p),
            }

    return {
        "benchmark_id": bench.get("benchmark_id"),
        "benchmark_sha256": sha256_file(benchmark_path),
        "benchmark_is_human_judgment": bool(bench.get("is_human_judgment", False)),
        "queries_profiled": len(queries),
        "candidates_per_query": len(queries[0]["candidates"]) if queries else 0,
        "top_k": top_k,
        "warmup": warmup,
        "repetitions": reps,
        "torch_num_threads": threads,
        "pipeline_load_ms": round(load_ms, 3),
        "gliner_status": getattr(engine.extractor, "gliner_status", None),
        "scoring_mode": engine.scoring_mode,
        "checkpoints": ckpts,
        "stages_ms": {k: summarize_samples(v) for k, v in stage_samples.items()},
        "uninstrumented_rank_candidates_ms": summarize_samples(prod_ms),
        "batch_size_sweep_tier1_ms": batch_sweep,
        "parity_sha256": parity_digest,
        "parity_entries": parity_entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile TriadRank ATS CPU hot paths.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--benchmark", type=Path, default=PROJECT_ROOT / "benchmarks/phase2/synthetic_benchmark.json")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-queries", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pdf-warmup", type=int, default=1)
    parser.add_argument("--pdf-reps", type=int, default=3)
    parser.add_argument("--synthetic-pdfs", type=int, default=8)
    parser.add_argument("--real-pdf-dir", type=Path, default=None)
    parser.add_argument("--real-pdf-limit", type=int, default=8)
    parser.add_argument("--pdf-mode", choices=("auto", "legacy"), default="auto")
    parser.add_argument("--sweep-batch-sizes", type=str, default="")
    args = parser.parse_args()

    sweep = [int(x.strip()) for x in args.sweep_batch_sizes.split(",") if x.strip()] or None

    payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": utc_now_iso(),
        "environment": collect_environment_metadata(),
        "contains_private_data": False,
        "pdf": _profile_pdf_parsing(
            warmup=args.pdf_warmup,
            reps=args.pdf_reps,
            synthetic_count=args.synthetic_pdfs,
            real_pdf_dir=args.real_pdf_dir,
            real_pdf_limit=args.real_pdf_limit,
            mode=args.pdf_mode,
        ),
        "pipeline": _profile_pipeline(
            benchmark_path=args.benchmark,
            warmup=args.warmup,
            reps=args.reps,
            top_k=args.top_k,
            max_queries=args.max_queries,
            threads=args.threads,
            sweep_batch_sizes=sweep,
        ),
    }

    write_json_atomic(args.out, payload)
    print(f"Saved profile to {args.out}")
    print(
        f"PDF ({payload['pdf']['mode']}): synthetic mean={payload['pdf']['synthetic']['batch_ms']['mean_ms']} ms/batch, "
        f"real={payload['pdf'].get('real_local_aggregate', {}).get('batch_ms', {}).get('mean_ms', 'n/a')} ms/batch"
    )
    stages = payload["pipeline"]["stages_ms"]
    for name in ("tier3_ms", "tier3_spacy_ms", "tier3_trie_ms", "tier2_ms", "tier1_ms", "evidence_ms", "total_ms"):
        print(f"  {name}: mean={stages[name]['mean_ms']} ms, p95={stages[name]['p95_ms']} ms")
    print(f"  parity_sha256: {payload['pipeline']['parity_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
