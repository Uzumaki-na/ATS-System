"""Targeted Phase 4 correction-pass regression tests.

Covers:
  1. Strict release-gate validation: strict booleans, source/provenance consistency,
     bounded finite metrics/counts/thresholds, non-finite JSON rejection, timestamps
     on all artifacts (incl. baseline & load), checkpoint & scoring-policy matching,
     baseline vs profile env/workload/PDF parity, and load-test gate invariants.
  2. Load test explicit retryable overload vs unready-503 error classification, and
     httpx trust_env=False / follow_redirects=False guarantees.
  3. Registry strict validation and Phase 2-compatible 2 MiB partial SHA-256 format.
  4. Observability explicit overload vs unready-503 error classification.
  5. BoundedAdmissionController deterministic grant/cancel/timeout race before event.set,
     shutdown+reset safety, no callbacks under lock, callback error safety, active worker
     cancel safety, queued disconnect recovery, and lifespan teardown isolation.
"""

from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import anyio
from fastapi.testclient import TestClient
import httpx
import pytest

import api.main as api
from api.concurrency import BoundedAdmissionController, InferenceOverloadError
from api.observability import ObservabilityManager
from pipeline.registry import (
    build_config_fingerprint,
    compute_partial_sha256_16,
    compute_sha256,
    validate_registry_manifest,
)
from scripts.phase4 import load_test as load_test_mod
from scripts.phase4.release_gate import (
    EXIT_INTEGRITY,
    EXIT_MALFORMED,
    EXIT_MISSING_HUMAN_EVIDENCE,
    EXIT_REGRESSION,
    EXIT_STALE,
    evaluate_release_gate,
)


def _setup_valid_env(tmp_path: Path):
    cfg = {
        "inference": {
            "scoring": {"mode": "weighted", "weights": {"content_overlap": 0.5, "category": 0.3, "cross_encoder": 0.2}},
            "retrieval_k": 100,
            "top_k": 50,
            "batch_size": 32,
            "tier3": {
                "use_skill_overlap": True,
                "skill_weight": 0.7,
                "keyword_weight": 0.3,
                "skill_extractor_mode": "trie",
                "use_gliner": True,
            },
        },
        "penalties": {"category_mismatch": 0.5},
        "categories": {"id_to_name": {i: f"CAT_{i}" for i in range(24)}},
        "models": {
            "cross_encoder": {"pretrained_model": "bert-base-uncased", "max_seq_length": 384, "num_classes": 3, "save_path": "ce.pt"},
            "category_encoder": {"pretrained_model": "distilbert-base-uncased", "max_seq_length": 256, "num_classes": 24, "save_path": "cat.pt"},
            "extractor": {"spacy_model": "en_core_web_sm"},
        },
    }
    ce = tmp_path / "ce.pt"
    cat = tmp_path / "cat.pt"
    ce.write_bytes(b"cross-encoder-weights-v1")
    cat.write_bytes(b"category-encoder-weights-v1")
    cfg_fp, cfg_snap = build_config_fingerprint(cfg)
    now_iso = datetime.now(timezone.utc).isoformat()
    ce_size, cat_size = ce.stat().st_size, cat.stat().st_size
    ce_partial, cat_partial = compute_partial_sha256_16(ce), compute_partial_sha256_16(cat)

    reg = {
        "schema_version": "1.0.0",
        "registry_id": "test-reg",
        "generated_at_utc": now_iso,
        "config_fingerprint_sha256": cfg_fp,
        "config_snapshot": cfg_snap,
        "compatibility": {"label_space_count": 24},
        "models": [
            {
                "model_id": "ce",
                "role": "cross_encoder",
                "version": "1.1.1",
                "artifact_path": "ce.pt",
                "size_bytes": ce_size,
                "partial_sha256_16": ce_partial,
                "sha256": compute_sha256(ce),
            },
            {
                "model_id": "cat",
                "role": "category_encoder",
                "version": "1.1.1",
                "artifact_path": "cat.pt",
                "size_bytes": cat_size,
                "partial_sha256_16": cat_partial,
                "sha256": compute_sha256(cat),
            },
        ],
        "quality_evidence": [
            {"evidence_type": "synthetic", "is_human_judgment": False, "evidence_id": "synth-1"},
        ],
        "approval_status": "pending_human_review",
        "approval_note": "No human release approval recorded.",
        "contains_private_data": False,
    }
    eval_doc = {
        "provenance": {
            "generated_at_utc": now_iso,
            "benchmark_source": "synthetic_authored",
            "benchmark_is_human_judgment": False,
            "benchmark_path": "benchmarks/phase2/synthetic_benchmark.json",
            "contains_private_data": False,
            "checkpoints": {
                "cross_encoder": {"path": "ce.pt", "exists": True, "size_bytes": ce_size, "partial_sha256_16": ce_partial},
                "category_encoder": {"path": "cat.pt", "exists": True, "size_bytes": cat_size, "partial_sha256_16": cat_partial},
            },
            "config_snapshot": {
                "scoring_mode": "weighted",
                "scoring_weights": {"content_overlap": 0.5, "category": 0.3, "cross_encoder": 0.2},
                "retrieval_k": 100,
                "default_top_k": 50,
                "batch_size": 32,
                "tier3": {
                    "use_skill_overlap": True,
                    "skill_weight": 0.7,
                    "keyword_weight": 0.3,
                    "skill_extractor_mode": "trie",
                    "use_gliner_configured": True,
                },
                "category_max_seq_length": 256,
                "cross_max_seq_length": 384,
            },
            "runtime": {
                "models_trained": True,
                "effective_scoring_mode": "weighted",
                "num_categories": 24,
            },
        },
        "ranking": {
            "benchmark_id": "synth-bench-v1",
            "source": "synthetic_authored",
            "is_human_judgment": False,
            "benchmark_summary": {"n_queries": 6},
            "macro_metrics": {
                "n_queries": 6,
                "ndcg_at_5": 0.89,
                "recall_at_5": 0.77,
                "pairwise_accuracy": 0.81,
                "hard_negative_topk_rate": 0.23,
            },
        },
    }
    env = {
        "python_version": "3.11.15",
        "platform": "test-os",
        "processor": "test-cpu",
        "cpu_count_logical": 4,
        "torch_version": "2.9.1+cpu",
        "torch_num_threads": 4,
        "cuda_available": False,
        "transformers_version": "4.57.6",
        "spacy_version": "3.7.5",
        "env": {
            "MODEL_DEVICE": "cpu",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
    }
    ckpts = {
        "cross_encoder": {"path": "ce.pt", "size_bytes": ce_size, "partial_sha256_16": ce_partial},
        "category_encoder": {"path": "cat.pt", "size_bytes": cat_size, "partial_sha256_16": cat_partial},
    }
    base_prof = {
        "generated_at_utc": now_iso,
        "contains_private_data": False,
        "environment": copy.deepcopy(env),
        "pdf": {
            "extraction_method": "auto",
            "warmup": 1,
            "repetitions": 3,
            "synthetic": {"docs_per_batch": 8, "total_pages_per_batch": 16, "batch_ms": {"mean_ms": 500.0}},
            "synthetic_parity_sha256": "b" * 64,
            "real_local_aggregate": {"docs_per_batch": 8, "total_pages_per_batch": 13, "source_count": 8, "batch_ms": {"mean_ms": 2000.0}},
            "real_parity_sha256": "c" * 64,
        },
        "pipeline": {
            "benchmark_id": "synth-bench-v1",
            "benchmark_sha256": "d" * 64,
            "benchmark_is_human_judgment": False,
            "queries_profiled": 6,
            "candidates_per_query": 10,
            "top_k": 5,
            "warmup": 1,
            "repetitions": 2,
            "torch_num_threads": 4,
            "scoring_mode": "weighted",
            "gliner_status": "fallback_regex",
            "checkpoints": copy.deepcopy(ckpts),
            "stages_ms": {"total_ms": {"mean_ms": 2000.0}},
            "parity_sha256": "a" * 64,
        },
    }
    after_prof = copy.deepcopy(base_prof)
    after_prof["pdf"]["synthetic"]["batch_ms"]["mean_ms"] = 300.0
    after_prof["pdf"]["real_local_aggregate"]["batch_ms"]["mean_ms"] = 1200.0
    after_prof["pipeline"]["stages_ms"]["total_ms"]["mean_ms"] = 1950.0
    load_doc = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_iso,
        "scope": "local_loopback_bounded",
        "target_host": "loopback",
        "contains_private_data": False,
        "cold_summary": {
            "total_requests": 1,
            "success_count": 1,
            "overload_count": 0,
            "timeout_count": 0,
            "error_count": 0,
            "status_codes": {"200": 1},
            "latency_ms": {"n": 1, "mean_ms": 150.0},
        },
        "warm_summary": {
            "total_requests": 12,
            "success_count": 11,
            "overload_count": 1,
            "timeout_count": 0,
            "error_count": 0,
            "status_codes": {"200": 11, "503": 1},
            "latency_ms": {"n": 12, "mean_ms": 200.0},
        },
        "by_concurrency": [
            {
                "concurrency": 1,
                "total_requests": 12,
                "success_count": 11,
                "overload_count": 1,
                "timeout_count": 0,
                "error_count": 0,
                "status_codes": {"200": 11, "503": 1},
            }
        ],
        "health_during_load": {
            "probe_count": 6,
            "ok_count": 6,
            "availability_pct": 100.0,
            "latency_ms": {"n": 6, "mean_ms": 3.0},
        },
    }
    paths = {
        "reg": tmp_path / "reg.json",
        "eval": tmp_path / "eval.json",
        "base": tmp_path / "base.json",
        "after": tmp_path / "after.json",
        "load": tmp_path / "load.json",
    }

    def write(r=reg, e=eval_doc, b=base_prof, a=after_prof, lt=load_doc):
        paths["reg"].write_text(json.dumps(r), encoding="utf-8")
        paths["eval"].write_text(json.dumps(e), encoding="utf-8")
        paths["base"].write_text(json.dumps(b), encoding="utf-8")
        paths["after"].write_text(json.dumps(a), encoding="utf-8")
        paths["load"].write_text(json.dumps(lt), encoding="utf-8")

    def run(**kwargs):
        return evaluate_release_gate(
            registry_path=paths["reg"],
            eval_path=paths["eval"],
            profile_path=paths["after"],
            baseline_path=paths["base"],
            load_test_path=paths["load"],
            project_root=tmp_path,
            cfg=cfg,
            **kwargs,
        )

    write()
    return cfg, reg, eval_doc, base_prof, after_prof, load_doc, paths, write, run


# ── 1. Release gate negative regression tests (individual) ───────────────────


def test_gate_happy_path_passes_with_load_test(tmp_path: Path):
    _, _, _, _, _, _, _, _, run = _setup_valid_env(tmp_path)
    res = run()
    assert res["passed"] is True
    assert res["exit_code"] == 0
    assert res["evidence_status"] == "synthetic_and_measured_only"
    assert set(res["inputs"].keys()) == {"registry", "eval_results", "profile", "baseline", "load_test"}


def test_gate_rejects_string_false_is_human_judgment(tmp_path: Path):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["ranking"]["is_human_judgment"] = "false"
    write(e=ev)
    res = run(require_human_evidence=True)
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED
    assert res["evidence_status"] != "human_verified"


def test_gate_rejects_int_is_human_judgment(tmp_path: Path):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["ranking"]["is_human_judgment"] = 1
    write(e=ev)
    res = run(require_human_evidence=True)
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED
    assert res["evidence_status"] != "human_verified"


def test_gate_rejects_ndcg_above_one(tmp_path: Path):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["ranking"]["macro_metrics"]["ndcg_at_5"] = 2
    write(e=ev)
    res = run()
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED


@pytest.mark.parametrize("field,bad_value", [
    ("ndcg_at_5", -0.1),
    ("pairwise_accuracy", 1.5),
    ("hard_negative_topk_rate", -0.01),
    ("hard_negative_topk_rate", True),
    ("recall_at_5", 1.2),
])
def test_gate_rejects_out_of_bounds_or_bool_quality_metrics(tmp_path: Path, field, bad_value):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["ranking"]["macro_metrics"][field] = bad_value
    write(e=ev)
    res = run()
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED


def test_gate_rejects_human_mismatch_ranking_vs_provenance(tmp_path: Path):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["ranking"]["is_human_judgment"] = True
    ev["provenance"]["benchmark_is_human_judgment"] = False
    write(e=ev)
    res = run(require_human_evidence=True)
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_INTEGRITY
    assert res["evidence_status"] != "human_verified"


def test_gate_rejects_synthetic_source_claiming_human(tmp_path: Path):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["ranking"]["is_human_judgment"] = True
    ev["provenance"]["benchmark_is_human_judgment"] = True
    write(e=ev)
    res = run(require_human_evidence=True)
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_INTEGRITY
    assert res["evidence_status"] != "human_verified"


def test_gate_rejects_source_mismatch_ranking_vs_provenance(tmp_path: Path):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["ranking"]["source"] = "human_panel_v1"
    ev["provenance"]["benchmark_source"] = "synthetic_authored"
    write(e=ev)
    res = run()
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_INTEGRITY


def test_gate_rejects_all_overload_zero_success_load_test(tmp_path: Path):
    _, _, _, _, _, lt, _, write, run = _setup_valid_env(tmp_path)
    lt["warm_summary"] = {
        "total_requests": 12,
        "success_count": 0,
        "overload_count": 12,
        "timeout_count": 0,
        "error_count": 0,
    }
    write(lt=lt)
    res = run()
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_REGRESSION


def test_gate_rejects_inconsistent_load_counts(tmp_path: Path):
    _, _, _, _, _, lt, _, write, run = _setup_valid_env(tmp_path)
    lt["warm_summary"]["success_count"] = 5
    write(lt=lt)
    res = run()
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED


def test_gate_rejects_status_codes_sum_mismatch(tmp_path: Path):
    _, _, _, _, _, lt, _, write, run = _setup_valid_env(tmp_path)
    lt["warm_summary"]["status_codes"] = {"200": 10}
    write(lt=lt)
    res = run()
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED


def test_gate_rejects_overload_rate_above_threshold(tmp_path: Path):
    _, _, _, _, _, lt, _, write, run = _setup_valid_env(tmp_path)
    lt["warm_summary"] = {
        "total_requests": 12,
        "success_count": 8,
        "overload_count": 4,
        "timeout_count": 0,
        "error_count": 0,
        "status_codes": {"200": 8, "503": 4},
    }
    write(lt=lt)
    res = run(max_overload_rate=0.25)
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_REGRESSION


def test_gate_rejects_low_health_during_load(tmp_path: Path):
    _, _, _, _, _, lt, _, write, run = _setup_valid_env(tmp_path)
    lt["health_during_load"]["ok_count"] = 4
    lt["health_during_load"]["availability_pct"] = 66.67
    write(lt=lt)
    res = run(min_health_availability_pct=99.0)
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_REGRESSION


def test_gate_rejects_missing_health_during_load(tmp_path: Path):
    _, _, _, _, _, lt, _, write, run = _setup_valid_env(tmp_path)
    del lt["health_during_load"]
    write(lt=lt)
    res = run()
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED


@pytest.mark.parametrize("target", ["eval", "after", "base", "load", "reg"])
def test_gate_rejects_nonfinite_json(tmp_path: Path, target):
    _, _, _, _, _, _, paths, _, run = _setup_valid_env(tmp_path)
    text = paths[target].read_text(encoding="utf-8")
    paths[target].write_text(text[:-1] + ', "bad_num": NaN}', encoding="utf-8")
    res = run()
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED


@pytest.mark.parametrize("kwargs", [
    {"min_ndcg_at_5": 1.5},
    {"max_age_days": 0.0},
    {"max_error_rate": float("nan")},
    {"max_overload_rate": -0.1},
    {"max_latency_regression_pct": float("inf")},
    {"min_health_availability_pct": 101.0},
    {"min_health_probes": 0},
])
def test_gate_rejects_invalid_thresholds(tmp_path: Path, kwargs):
    _, _, _, _, _, _, _, _, run = _setup_valid_env(tmp_path)
    res = run(**kwargs)
    assert res["passed"] is False
    assert res["exit_code"] == EXIT_MALFORMED


def test_gate_rejects_stale_baseline_and_load_timestamps(tmp_path: Path):
    _, _, _, base, _, lt, _, write, run = _setup_valid_env(tmp_path)
    old_iso = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
    base["generated_at_utc"] = old_iso
    write(b=base)
    res_b = run()
    assert res_b["exit_code"] == EXIT_STALE

    _, _, _, base2, _, lt2, _, write2, run2 = _setup_valid_env(tmp_path)
    lt2["generated_at_utc"] = old_iso
    write2(b=base2, lt=lt2)
    res_lt = run2()
    assert res_lt["exit_code"] == EXIT_STALE


def test_gate_rejects_naive_timestamp(tmp_path: Path):
    _, _, _, base, _, _, _, write, run = _setup_valid_env(tmp_path)
    base["generated_at_utc"] = "2026-12-30T10:00:00"
    write(b=base)
    res = run()
    assert res["exit_code"] == EXIT_MALFORMED


def test_gate_rejects_eval_checkpoint_fingerprint_mismatch(tmp_path: Path):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["provenance"]["checkpoints"]["cross_encoder"]["partial_sha256_16"] = "0" * 16
    write(e=ev)
    res = run()
    assert res["exit_code"] == EXIT_INTEGRITY


def test_gate_rejects_eval_scoring_policy_mismatch(tmp_path: Path):
    _, _, ev, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    ev["provenance"]["config_snapshot"]["scoring_mode"] = "coverage"
    write(e=ev)
    res = run()
    assert res["exit_code"] == EXIT_INTEGRITY


def test_gate_rejects_baseline_vs_profile_env_mismatch(tmp_path: Path):
    _, _, _, _, after, _, _, write, run = _setup_valid_env(tmp_path)
    after["environment"]["env"]["OMP_NUM_THREADS"] = "8"
    write(a=after)
    res = run()
    assert res["exit_code"] == EXIT_INTEGRITY


def test_gate_rejects_baseline_vs_profile_workload_mismatch(tmp_path: Path):
    _, _, _, _, after, _, _, write, run = _setup_valid_env(tmp_path)
    after["pipeline"]["queries_profiled"] = 3
    write(a=after)
    res = run()
    assert res["exit_code"] == EXIT_INTEGRITY


def test_gate_rejects_baseline_vs_profile_pdf_parity_mismatch(tmp_path: Path):
    _, _, _, _, after, _, _, write, run = _setup_valid_env(tmp_path)
    after["pdf"]["synthetic_parity_sha256"] = "f" * 64
    write(a=after)
    res = run()
    assert res["exit_code"] == EXIT_INTEGRITY


def test_gate_rejects_baseline_vs_profile_checkpoint_mismatch(tmp_path: Path):
    _, _, _, _, after, _, _, write, run = _setup_valid_env(tmp_path)
    after["pipeline"]["checkpoints"]["category_encoder"]["partial_sha256_16"] = "1" * 16
    write(a=after)
    res = run()
    assert res["exit_code"] == EXIT_INTEGRITY


def test_gate_rejects_registry_evidence_source_sha256_mismatch(tmp_path: Path):
    _, reg, _, _, _, _, _, write, run = _setup_valid_env(tmp_path)
    reg["quality_evidence"][0]["source_artifact"] = "eval.json"
    reg["quality_evidence"][0]["source_sha256"] = "0" * 64
    write(r=reg)
    res = run()
    assert res["exit_code"] == EXIT_INTEGRITY


def test_gate_cli_nonzero_for_invalid_threshold_and_nonfinite_json(tmp_path: Path):
    _, _, _, _, _, _, paths, _, _ = _setup_valid_env(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.phase4.release_gate",
            "--registry", str(paths["reg"]),
            "--eval-results", str(paths["eval"]),
            "--profile", str(paths["after"]),
            "--baseline", str(paths["base"]),
            "--load-test", str(paths["load"]),
            "--min-ndcg-at-5", "1.5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_MALFORMED

    bad = paths["load"].read_text(encoding="utf-8")
    paths["load"].write_text(bad[:-1] + ', "x": Infinity}', encoding="utf-8")
    proc2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.phase4.release_gate",
            "--registry", str(paths["reg"]),
            "--eval-results", str(paths["eval"]),
            "--profile", str(paths["after"]),
            "--baseline", str(paths["base"]),
            "--load-test", str(paths["load"]),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == EXIT_MALFORMED


# ── 2. Load test classification & httpx loopback safety ──────────────────────


def test_load_test_classifies_unready_503_as_error_not_overload():
    req = httpx.Request("POST", "http://127.0.0.1:8000/rank/single")
    unready = httpx.Response(503, json={"detail": "Pipeline not initialized."}, request=req)
    assert load_test_mod._classify_response(unready) == ("error", "http_503_non_overload")

    degraded = httpx.Response(503, json={"detail": {"status": "degraded", "pipeline_ready": False}}, request=req)
    assert load_test_mod._classify_response(degraded) == ("error", "http_503_non_overload")

    retryable = httpx.Response(
        503,
        json={"detail": "Queue full", "code": "inference_overloaded", "retryable": True},
        headers={"Retry-After": "1", "X-Error-Code": "inference_overloaded"},
        request=req,
    )
    assert load_test_mod._classify_response(retryable) == ("overload", "inference_overloaded")

    non_retryable_429 = httpx.Response(429, json={"detail": "Rate limit exceeded"}, request=req)
    assert load_test_mod._classify_response(non_retryable_429) == ("error", "http_429_non_retryable")


def test_load_test_client_disables_trust_env_and_redirects():
    client = load_test_mod._new_loopback_client()
    try:
        assert client.trust_env is False
        assert client.follow_redirects is False
    finally:
        client.close()


# ── 3. Registry strict validation & Phase 2 fingerprint parity ───────────────


def test_registry_strict_validation_and_phase2_fingerprint(tmp_path: Path):
    cfg, reg, _, _, _, _, _, _, _ = _setup_valid_env(tmp_path)

    # String boolean in quality_evidence rejected
    bad_bool = copy.deepcopy(reg)
    bad_bool["quality_evidence"][0]["is_human_judgment"] = "false"
    rep = validate_registry_manifest(bad_bool, tmp_path, cfg=cfg)
    assert rep["ok"] is False
    assert rep["failure_category"] == "malformed"

    # Human claim with synthetic id rejected
    fake_human = copy.deepcopy(reg)
    fake_human["quality_evidence"] = [
        {"evidence_id": "synthetic-fake", "evidence_type": "human", "is_human_judgment": True}
    ]
    rep2 = validate_registry_manifest(fake_human, tmp_path, cfg=cfg)
    assert rep2["ok"] is False
    assert rep2["failure_category"] == "integrity"

    # Contradictory approval_note rejected
    bad_app = copy.deepcopy(reg)
    bad_app["quality_evidence"] = [
        {"evidence_id": "real-adjudication-1", "evidence_type": "human", "is_human_judgment": True}
    ]
    bad_app["approval_status"] = "approved_human"
    bad_app["approval_note"] = "No human release approval recorded."
    rep3 = validate_registry_manifest(bad_app, tmp_path, cfg=cfg)
    assert rep3["ok"] is False
    assert rep3["failure_category"] == "integrity"

    # Phase 2 2 MiB partial SHA-256 formula match
    blob = tmp_path / "big.bin"
    data = (b"A" * (2 * 1024 * 1024)) + (b"M" * 1024) + (b"Z" * (2 * 1024 * 1024))
    blob.write_bytes(data)
    h = hashlib.sha256()
    chunk = 2 * 1024 * 1024
    h.update(data[:chunk])
    h.update(data[-chunk:])
    h.update(str(len(data)).encode("utf-8"))
    assert compute_partial_sha256_16(blob) == h.hexdigest()[:16]


# ── 4. Observability explicit 503 classification ─────────────────────────────


def test_observability_classifies_unready_503_as_error_not_overload(monkeypatch):
    obs = ObservabilityManager(otel_enabled=False)
    obs.record_request("POST", "/rank", 503, 5.0)
    obs.record_request("POST", "/rank", 503, 2.0, error_code="inference_overloaded", retryable=True)
    snap = obs.snapshot()
    outcomes = snap["routes"]["POST /rank"]["outcomes"]
    assert outcomes["error"] == 1
    assert outcomes["overloaded"] == 1

    # End-to-end middleware check on unready pipeline
    monkeypatch.setattr(api, "pipeline", None)
    monkeypatch.setattr(api, "observability", ObservabilityManager(otel_enabled=False))
    client = TestClient(api.app)
    r = client.post(
        "/rank/single",
        json={
            "candidate_text": "Python engineer",
            "job_description": "Python role",
            "job_category": "ENGINEERING",
        },
    )
    assert r.status_code == 503
    stats = client.get("/runtime/stats").json()
    assert stats["routes"]["POST /rank/single"]["outcomes"].get("error", 0) == 1
    assert stats["routes"]["POST /rank/single"]["outcomes"].get("overloaded", 0) == 0
    client.close()


# ── 5. BoundedAdmissionController deterministic race & lifecycle tests ───────


def test_admission_cancel_before_event_set_does_not_leak_capacity(monkeypatch):
    async def exercise():
        ctrl = BoundedAdmissionController(max_concurrency=1, max_queue=2, queue_timeout_seconds=2.0)
        loop = asyncio.get_running_loop()
        orig_call = loop.call_soon_threadsafe
        deferred = []
        defer_enabled = {"on": False}

        def delayed_call(fn, *args):
            if defer_enabled["on"]:
                deferred.append((fn, args))
                return None
            return orig_call(fn, *args)

        monkeypatch.setattr(loop, "call_soon_threadsafe", delayed_call)

        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with ctrl.slot():
                entered.set()
                await release.wait()

        async def waiter():
            async with ctrl.slot():
                await asyncio.sleep(0)

        t_hold = asyncio.create_task(holder())
        await entered.wait()
        t_wait = asyncio.create_task(waiter())
        await asyncio.sleep(0.02)
        assert ctrl.snapshot()["queued"] == 1

        # Grant slot to t_wait inside release, but HOLD event.set() in `deferred`!
        defer_enabled["on"] = True
        release.set()
        await t_hold
        assert len(deferred) == 1
        assert ctrl.snapshot()["active"] == 1  # granted to t_wait before ev.set ran

        # Cancel t_wait BEFORE deferred ev.set() runs -> must recover active slot!
        t_wait.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_wait

        # Run deferred ev.set() now — must be harmless, no double-release!
        defer_enabled["on"] = False
        for fn, args in deferred:
            orig_call(fn, *args)
        await asyncio.sleep(0.01)

        snap = ctrl.snapshot()
        assert snap["active"] == 0
        assert snap["queued"] == 0

        # Subsequent request acquires cleanly.
        async with ctrl.slot():
            assert ctrl.snapshot()["active"] == 1
        assert ctrl.snapshot()["active"] == 0

    asyncio.run(exercise())


def test_admission_timeout_before_event_set_hands_slot_to_next_waiter(monkeypatch):
    async def exercise():
        ctrl = BoundedAdmissionController(max_concurrency=1, max_queue=2, queue_timeout_seconds=0.12)
        loop = asyncio.get_running_loop()
        orig_call = loop.call_soon_threadsafe
        deferred = []
        defer_enabled = {"on": False}

        def delayed_call(fn, *args):
            if defer_enabled["on"]:
                deferred.append((fn, args))
                return None
            return orig_call(fn, *args)

        monkeypatch.setattr(loop, "call_soon_threadsafe", delayed_call)

        entered = asyncio.Event()
        release = asyncio.Event()
        w2_ran = asyncio.Event()

        async def holder():
            async with ctrl.slot():
                entered.set()
                await release.wait()

        async def w1():
            with pytest.raises(InferenceOverloadError) as exc_info:
                async with ctrl.slot():
                    pass
            assert exc_info.value.code == "inference_queue_timeout"

        async def w2():
            async with ctrl.slot():
                w2_ran.set()

        t_hold = asyncio.create_task(holder())
        await entered.wait()
        t_w1 = asyncio.create_task(w1())
        await asyncio.sleep(0.02)
        # Increase timeout just before enqueueing w2 so w2 survives w1's timeout
        ctrl.queue_timeout_seconds = 1.0
        t_w2 = asyncio.create_task(w2())
        await asyncio.sleep(0.02)
        assert ctrl.snapshot()["queued"] == 2

        # Release holder while deferring ev.set for w1
        defer_enabled["on"] = True
        release.set()
        await t_hold
        assert len(deferred) == 1
        defer_enabled["on"] = False

        # w1 times out before its ev.set executes; slot must pass straight to w2!
        await t_w1
        await asyncio.wait_for(w2_ran.wait(), timeout=1.0)
        await t_w2
        assert ctrl.snapshot()["active"] == 0
        assert ctrl.snapshot()["queued"] == 0

    asyncio.run(exercise())


def test_admission_call_soon_threadsafe_runtime_error_recovers_capacity(monkeypatch):
    async def exercise():
        ctrl = BoundedAdmissionController(max_concurrency=1, max_queue=2, queue_timeout_seconds=1.0)
        loop = asyncio.get_running_loop()
        orig_call = loop.call_soon_threadsafe
        fail_once = {"on": False}

        def flaky_call(fn, *args):
            if fail_once["on"]:
                fail_once["on"] = False
                raise RuntimeError("loop closing")
            return orig_call(fn, *args)

        monkeypatch.setattr(loop, "call_soon_threadsafe", flaky_call)

        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with ctrl.slot():
                entered.set()
                await release.wait()

        async def waiter():
            async with ctrl.slot():
                await asyncio.sleep(0)

        t_hold = asyncio.create_task(holder())
        await entered.wait()
        t_wait = asyncio.create_task(waiter())
        await asyncio.sleep(0.02)

        fail_once["on"] = True
        release.set()
        await t_hold

        # Capacity recovered immediately despite RuntimeError on call_soon_threadsafe!
        assert ctrl.snapshot()["active"] == 0
        t_wait.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_wait
        assert ctrl.snapshot()["active"] == 0
        assert ctrl.snapshot()["queued"] == 0

    asyncio.run(exercise())


def test_admission_shutdown_then_reset_never_admits_shutdown_waiter_or_clears_active():
    async def exercise():
        ctrl = BoundedAdmissionController(max_concurrency=1, max_queue=2, queue_timeout_seconds=2.0)
        entered = asyncio.Event()
        release = asyncio.Event()
        waiter_admitted = False
        waiter_code = None

        async def holder():
            async with ctrl.slot():
                entered.set()
                await release.wait()

        async def waiter():
            nonlocal waiter_admitted, waiter_code
            try:
                async with ctrl.slot():
                    waiter_admitted = True
            except InferenceOverloadError as exc:
                waiter_code = exc.code

        t_hold = asyncio.create_task(holder())
        await entered.wait()
        t_wait = asyncio.create_task(waiter())
        await asyncio.sleep(0.02)

        # Shutdown while holder is active and waiter is queued, then immediately restart!
        ctrl.begin_shutdown()
        ctrl.reset_for_startup()

        # Active slot MUST NOT be cleared while old holder is still executing!
        assert ctrl.snapshot()["active"] == 1
        assert ctrl.snapshot()["shutting_down"] is False

        # Shutdown waiter MUST still be rejected even after reset_for_startup()!
        await t_wait
        assert waiter_admitted is False
        assert waiter_code == "inference_shutting_down"

        # Finish old holder -> active returns cleanly to 0.
        release.set()
        await t_hold
        assert ctrl.snapshot()["active"] == 0

    asyncio.run(exercise())


def test_admission_callback_runs_outside_lock_and_errors_do_not_leak_slot():
    async def exercise():
        ctrl = BoundedAdmissionController(max_concurrency=1, max_queue=1, queue_timeout_seconds=1.0)
        lock_free_observed = []

        def broken_cb(wait_ms, outcome):
            # Calling snapshot() acquires _state_lock; would deadlock if callback ran under lock!
            lock_free_observed.append(ctrl.snapshot()["active"])
            raise RuntimeError("telemetry boom")

        async with ctrl.slot(on_wait_complete=broken_cb):
            assert ctrl.snapshot()["active"] == 1
        assert lock_free_observed == [1]
        assert ctrl.snapshot()["active"] == 0

    asyncio.run(exercise())


def test_admission_active_worker_cancel_waits_until_worker_finishes():
    started = threading.Event()
    finished = threading.Event()
    release = threading.Event()

    def worker():
        started.set()
        release.wait(2.0)
        finished.set()

    async def exercise():
        ctrl = BoundedAdmissionController(max_concurrency=1, max_queue=0, queue_timeout_seconds=1.0)

        async def request_task():
            async with ctrl.slot():
                await anyio.to_thread.run_sync(worker, abandon_on_cancel=False)

        t = asyncio.create_task(request_task())
        await asyncio.to_thread(started.wait, 1.0)
        assert ctrl.snapshot()["active"] == 1

        t.cancel()
        await asyncio.sleep(0.05)
        # Worker is still running -> active permit MUST still be held!
        assert finished.is_set() is False
        assert ctrl.snapshot()["active"] == 1

        release.set()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert finished.is_set() is True
        assert ctrl.snapshot()["active"] == 0

    asyncio.run(exercise())


def test_admission_queued_disconnect_cancellation_recovers_queue():
    async def exercise():
        ctrl = BoundedAdmissionController(max_concurrency=1, max_queue=1, queue_timeout_seconds=2.0)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with ctrl.slot():
                entered.set()
                await release.wait()

        async def queued():
            async with ctrl.slot():
                await asyncio.sleep(0)

        t_hold = asyncio.create_task(holder())
        await entered.wait()
        t_q1 = asyncio.create_task(queued())
        await asyncio.sleep(0.02)
        assert ctrl.snapshot()["queued"] == 1

        t_q1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_q1
        assert ctrl.snapshot()["queued"] == 0

        # New waiter can enqueue and complete after disconnect recovery.
        t_q2 = asyncio.create_task(queued())
        await asyncio.sleep(0.02)
        assert ctrl.snapshot()["queued"] == 1
        release.set()
        await asyncio.gather(t_hold, t_q2)
        assert ctrl.snapshot()["active"] == 0
        assert ctrl.snapshot()["queued"] == 0

    asyncio.run(exercise())


def test_lifespan_teardown_keeps_old_controller_closed_and_preserves_direct_testclient(monkeypatch):
    monkeypatch.setattr(api, "TriadRankPipeline", lambda **kwargs: SimpleNamespace(_models_trained=True, extractor=SimpleNamespace(gliner_status="fallback_regex")))
    old_ctrl = BoundedAdmissionController(max_concurrency=1, max_queue=2, queue_timeout_seconds=1.0)
    monkeypatch.setattr(api, "admission", old_ctrl)

    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200
        assert old_ctrl.is_shutting_down is False

    # Old controller stays permanently closed after teardown.
    assert old_ctrl.is_shutting_down is True
    # Direct reuse of TestClient(api.app) without lifespan stays healthy.
    direct = TestClient(api.app)
    try:
        assert direct.get("/health").status_code == 200
        assert api.admission is not old_ctrl
        assert api.admission.is_shutting_down is False
    finally:
        direct.close()
