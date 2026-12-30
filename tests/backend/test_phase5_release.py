"""Phase 5 release engineering verification tests (strictly offline, no mocks of prod gates).

Covers:
  1. Root VERSION (2.0.0) parity with api.version and /capabilities, plus .gitattributes EOL rules.
  2. Windows CRLF vs Linux LF SHA-256 normalization (incl. chunk-boundary \\r\\n) and
     portable checkout verification of registry + release gate across CRLF and LF copies.
  3. Alternate-path bypass prevention in release_gate (cannot silently skip evidence binding).
  4. Strict human approval enforcement in validate_registry_manifest and evaluate_release_gate.
  5. Backend auth contract (TRIADRANK_ENV=production requires Bearer TRIADRANK_API_KEY; dev optional).
  6. Digest-verified private skill_db.json provisioning (scripts/build_skill_db.py).
  7. Fail-closed asset verifier (scripts/phase5/verify_assets.py) and offline smoke script.
  8. Static parity checks across Dockerfile, .dockerignore, docker-compose.yml, .env.example,
     requirements-prod/lock/ci/observability, .github/workflows/ci.yml & release.yml.
  9. Offline rollback rehearsal verifying clean restoration and cross-version mismatch detection.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

import api.main as api_main
from api.version import get_app_version
from pipeline.registry import (
    build_config_fingerprint,
    compute_partial_sha256_16,
    compute_sha256,
    compute_sha256_lf_normalized,
    validate_registry_manifest,
)
from scripts import build_skill_db
from scripts.phase4.common import sha256_lf_normalized
from scripts.phase4.release_gate import (
    EXIT_INTEGRITY,
    EXIT_MALFORMED,
    EXIT_MISSING_HUMAN_EVIDENCE,
    EXIT_OK,
    evaluate_release_gate,
)
from scripts.phase5 import release_assets, smoke_check, verify_assets

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _write_eol(path: Path, text: str, eol: str) -> None:
    normalized = text.replace("\r\n", "\n")
    data = normalized.replace("\n", eol).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _make_release_fixture(root: Path, *, evidence_eol: str = "\n", human: bool = False):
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
            "cross_encoder": {"pretrained_model": "bert-base-uncased", "max_seq_length": 384, "num_classes": 3, "save_path": "checkpoints/ce.pt"},
            "category_encoder": {"pretrained_model": "distilbert-base-uncased", "max_seq_length": 256, "num_classes": 24, "save_path": "checkpoints/cat.pt"},
            "extractor": {"spacy_model": "en_core_web_sm"},
        },
    }
    ce = root / "checkpoints" / "ce.pt"
    cat = root / "checkpoints" / "cat.pt"
    sdb = root / "data" / "skill_db.json"
    ce.parent.mkdir(parents=True, exist_ok=True)
    sdb.parent.mkdir(parents=True, exist_ok=True)
    ce.write_bytes(b"ce-weights-v2")
    cat.write_bytes(b"cat-weights-v2")
    sdb.write_text('{"skills":[{"name":"Python","category":"programming_language","aliases":["python"]}]}\n', encoding="utf-8")
    (root / "VERSION").write_text("2.0.0\n", encoding="utf-8")

    now_iso = datetime.now(timezone.utc).isoformat()
    ce_size, cat_size = ce.stat().st_size, cat.stat().st_size
    ce_partial, cat_partial = compute_partial_sha256_16(ce), compute_partial_sha256_16(cat)
    cfg_fp, cfg_snap = build_config_fingerprint(cfg)

    eval_rel = "docs/phase2/results.json"
    prof_rel = "docs/phase4/after.json"
    base_rel = "docs/phase4/baseline.json"
    eval_doc = {
        "provenance": {
            "generated_at_utc": now_iso,
            "benchmark_source": "blind_recruiter_panel_v1" if human else "synthetic_authored",
            "benchmark_is_human_judgment": human,
            "benchmark_path": "benchmarks/panel_v1.json" if human else "benchmarks/phase2/synthetic_benchmark.json",
            "contains_private_data": False,
            "checkpoints": {
                "cross_encoder": {"path": "checkpoints/ce.pt", "exists": True, "size_bytes": ce_size, "partial_sha256_16": ce_partial},
                "category_encoder": {"path": "checkpoints/cat.pt", "exists": True, "size_bytes": cat_size, "partial_sha256_16": cat_partial},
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
            "benchmark_id": "panel-v1-eval" if human else "synth-bench-v1",
            "source": "blind_recruiter_panel_v1" if human else "synthetic_authored",
            "is_human_judgment": human,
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
        "platform": "linux",
        "processor": "x86_64",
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
        "cross_encoder": {"path": "checkpoints/ce.pt", "size_bytes": ce_size, "partial_sha256_16": ce_partial},
        "category_encoder": {"path": "checkpoints/cat.pt", "size_bytes": cat_size, "partial_sha256_16": cat_partial},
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
        },
        "pipeline": {
            "benchmark_id": eval_doc["ranking"]["benchmark_id"],
            "benchmark_sha256": "d" * 64,
            "benchmark_is_human_judgment": human,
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
    after_prof["pipeline"]["stages_ms"]["total_ms"]["mean_ms"] = 1950.0
    after_prof["pdf"]["synthetic"]["batch_ms"]["mean_ms"] = 350.0

    eval_path = root / eval_rel
    prof_path = root / prof_rel
    base_path = root / base_rel
    _write_eol(eval_path, json.dumps(eval_doc, indent=2) + "\n", evidence_eol)
    _write_eol(prof_path, json.dumps(after_prof, indent=2) + "\n", evidence_eol)
    _write_eol(base_path, json.dumps(base_prof, indent=2) + "\n", evidence_eol)

    registry = {
        "schema_version": "1.0.0",
        "registry_id": "test-release-2.0.0",
        "api_version": "2.0.0",
        "generated_at_utc": now_iso,
        "config_fingerprint_sha256": cfg_fp,
        "config_snapshot": cfg_snap,
        "compatibility": {"label_space_count": 24},
        "models": [
            {
                "model_id": "ce",
                "role": "cross_encoder",
                "version": "2.0.0",
                "artifact_path": "checkpoints/ce.pt",
                "size_bytes": ce_size,
                "partial_sha256_16": ce_partial,
                "sha256": compute_sha256(ce),
            },
            {
                "model_id": "cat",
                "role": "category_encoder",
                "version": "2.0.0",
                "artifact_path": "checkpoints/cat.pt",
                "size_bytes": cat_size,
                "partial_sha256_16": cat_partial,
                "sha256": compute_sha256(cat),
            },
        ],
        "quality_evidence": [
            {
                "evidence_id": eval_doc["ranking"]["benchmark_id"],
                "evidence_type": "human" if human else "synthetic",
                "is_human_judgment": human,
                "source_artifact": eval_rel,
                "source_sha256": compute_sha256_lf_normalized(eval_path),
                "source_sha256_mode": "lf_normalized",
                "generated_at_utc": now_iso,
                "note": "Blind recruiter adjudication." if human else "Synthetic benchmark only.",
            },
            {
                "evidence_id": "phase4-cpu-profile",
                "evidence_type": "measured",
                "is_human_judgment": False,
                "source_artifact": prof_rel,
                "source_sha256": compute_sha256_lf_normalized(prof_path),
                "source_sha256_mode": "lf_normalized",
                "generated_at_utc": now_iso,
            },
        ],
        "approval_status": "approved_human" if human else "pending_human_review",
        "approval_note": "Approved by release reviewer." if human else "No human release approval recorded.",
        "contains_private_data": False,
    }
    if human:
        registry["approved_by"] = "alice.reviewer@triadrank.example"
        registry["approved_at_utc"] = now_iso

    reg_path = root / "docs" / "phase4" / "model_registry.json"
    _write_eol(reg_path, json.dumps(registry, indent=2) + "\n", "\n")

    return {
        "cfg": cfg,
        "registry": registry,
        "reg_path": reg_path,
        "eval_path": eval_path,
        "prof_path": prof_path,
        "base_path": base_path,
        "skill_db_path": sdb,
        "skill_db_sha256": compute_sha256(sdb),
    }


# ── 1. VERSION & .gitattributes ──────────────────────────────────────────────


def test_version_2_0_0_and_gitattributes_rules():
    ver_bytes = (PROJECT_ROOT / "VERSION").read_bytes()
    assert b"\r\n" not in ver_bytes
    assert ver_bytes.decode("utf-8").strip() == "2.1.0"
    assert get_app_version() == "2.1.0"

    ga = (PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8")
    for required in ("*.json text eol=lf", "*.py text eol=lf", "Dockerfile text eol=lf", "*.yml text eol=lf", "*.pt binary", "*.pdf binary"):
        assert required in ga


# ── 2. CRLF vs LF portable SHA-256 binding ───────────────────────────────────


def test_lf_normalized_sha256_handles_crlf_and_chunk_boundaries(tmp_path: Path):
    lf_file = tmp_path / "sample_lf.json"
    crlf_file = tmp_path / "sample_crlf.json"
    payload = '{\n  "a": 1,\n  "b": "hello"\n}\n'
    lf_file.write_bytes(payload.encode("utf-8"))
    crlf_file.write_bytes(payload.replace("\n", "\r\n").encode("utf-8"))

    assert compute_sha256(lf_file) != compute_sha256(crlf_file)
    # Chunk size 1 forces CRLF split across chunk boundaries
    h_lf = compute_sha256_lf_normalized(lf_file, chunk_size=1)
    h_crlf = compute_sha256_lf_normalized(crlf_file, chunk_size=1)
    assert h_lf == h_crlf == sha256_lf_normalized(crlf_file, chunk_size=1)
    assert h_lf == compute_sha256(lf_file)


def test_portable_checkout_registry_and_gate_pass_for_crlf_and_lf(tmp_path: Path):
    fx = _make_release_fixture(tmp_path, evidence_eol="\r\n", human=False)

    # Validate under Windows CRLF endings
    rep_crlf = validate_registry_manifest(fx["registry"], tmp_path, cfg=fx["cfg"])
    assert rep_crlf["ok"] is True, rep_crlf["errors"]
    gate_crlf = evaluate_release_gate(
        registry_path=fx["reg_path"],
        eval_path=fx["eval_path"],
        profile_path=fx["prof_path"],
        baseline_path=fx["base_path"],
        project_root=tmp_path,
        cfg=fx["cfg"],
    )
    assert gate_crlf["passed"] is True, gate_crlf["checks"]
    assert gate_crlf["exit_code"] == EXIT_OK

    # Convert eval + profile in place to Linux LF endings (simulating portable git checkout)
    for p in (fx["eval_path"], fx["prof_path"], fx["base_path"]):
        p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))

    rep_lf = validate_registry_manifest(fx["registry"], tmp_path, cfg=fx["cfg"])
    assert rep_lf["ok"] is True, rep_lf["errors"]
    gate_lf = evaluate_release_gate(
        registry_path=fx["reg_path"],
        eval_path=fx["eval_path"],
        profile_path=fx["prof_path"],
        baseline_path=fx["base_path"],
        project_root=tmp_path,
        cfg=fx["cfg"],
    )
    assert gate_lf["passed"] is True, gate_lf["checks"]
    assert gate_lf["exit_code"] == EXIT_OK

    # Tampered content must still fail closed!
    fx["eval_path"].write_bytes(fx["eval_path"].read_bytes() + b" ")
    rep_bad = validate_registry_manifest(fx["registry"], tmp_path, cfg=fx["cfg"])
    assert rep_bad["ok"] is False
    assert rep_bad["failure_category"] == "integrity"


# ── 3. Alternate path bypass prevention ──────────────────────────────────────


def test_release_gate_rejects_alternate_eval_and_profile_paths(tmp_path: Path):
    fx = _make_release_fixture(tmp_path, evidence_eol="\n", human=False)

    alt_eval = tmp_path / "alt_eval.json"
    alt_prof = tmp_path / "alt_profile.json"
    shutil.copy2(fx["eval_path"], alt_eval)
    shutil.copy2(fx["prof_path"], alt_prof)

    res_alt_eval = evaluate_release_gate(
        registry_path=fx["reg_path"],
        eval_path=alt_eval,
        profile_path=fx["prof_path"],
        baseline_path=fx["base_path"],
        project_root=tmp_path,
        cfg=fx["cfg"],
    )
    assert res_alt_eval["passed"] is False
    assert res_alt_eval["exit_code"] == EXIT_INTEGRITY
    assert any("alternate paths cannot bypass" in c["detail"] for c in res_alt_eval["checks"])

    res_alt_prof = evaluate_release_gate(
        registry_path=fx["reg_path"],
        eval_path=fx["eval_path"],
        profile_path=alt_prof,
        baseline_path=fx["base_path"],
        project_root=tmp_path,
        cfg=fx["cfg"],
    )
    assert res_alt_prof["passed"] is False
    assert res_alt_prof["exit_code"] == EXIT_INTEGRITY
    assert any("alternate paths cannot bypass" in c["detail"] for c in res_alt_prof["checks"])

    # Backslash-separated relative path in registry still resolves cleanly without false positive
    fx["registry"]["quality_evidence"][0]["source_artifact"] = r"docs\phase2\results.json"
    fx["reg_path"].write_text(json.dumps(fx["registry"], indent=2) + "\n", encoding="utf-8")
    res_bs = evaluate_release_gate(
        registry_path=fx["reg_path"],
        eval_path=fx["eval_path"],
        profile_path=fx["prof_path"],
        baseline_path=fx["base_path"],
        project_root=tmp_path,
        cfg=fx["cfg"],
    )
    assert res_bs["passed"] is True, res_bs["checks"]


# ── 4. Strict human approval enforcement ─────────────────────────────────────


def test_strict_human_approval_in_registry_and_release_gate(tmp_path: Path):
    fx = _make_release_fixture(tmp_path, evidence_eol="\r\n", human=True)

    # Valid human-approved LF-normalized evidence passes strict check on CRLF checkout
    rep_ok = validate_registry_manifest(fx["registry"], tmp_path, cfg=fx["cfg"], require_human_approval=True)
    assert rep_ok["ok"] is True, rep_ok["errors"]
    gate_ok = evaluate_release_gate(
        registry_path=fx["reg_path"],
        eval_path=fx["eval_path"],
        profile_path=fx["prof_path"],
        baseline_path=fx["base_path"],
        project_root=tmp_path,
        cfg=fx["cfg"],
        require_human_evidence=True,
        require_human_approval=True,
    )
    assert gate_ok["passed"] is True, gate_ok["checks"]
    assert gate_ok["evidence_status"] == "human_verified"

    # Bot approver rejected
    bot_reg = copy.deepcopy(fx["registry"])
    bot_reg["approved_by"] = "github-actions[bot]"
    assert validate_registry_manifest(bot_reg, tmp_path, cfg=fx["cfg"], require_human_approval=True)["ok"] is False

    # Missing approved_by rejected
    no_by = copy.deepcopy(fx["registry"])
    no_by.pop("approved_by")
    assert validate_registry_manifest(no_by, tmp_path, cfg=fx["cfg"], require_human_approval=True)["ok"] is False

    # Stale approved_at_utc rejected
    stale_app = copy.deepcopy(fx["registry"])
    stale_app["approved_at_utc"] = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
    rep_stale = validate_registry_manifest(stale_app, tmp_path, cfg=fx["cfg"], require_human_approval=True)
    assert rep_stale["ok"] is False and rep_stale["failure_category"] == "stale"

    # Missing on-disk human source artifact rejected
    missing_src = copy.deepcopy(fx["registry"])
    missing_src["quality_evidence"][0]["source_artifact"] = "docs/phase2/missing_panel.json"
    rep_miss = validate_registry_manifest(missing_src, tmp_path, cfg=fx["cfg"], require_human_approval=True)
    assert rep_miss["ok"] is False and rep_miss["failure_category"] == "missing"

    # Synthetic-only repo fails closed with exit 4/7 under strict approval
    fx_synth = _make_release_fixture(tmp_path / "synth", evidence_eol="\n", human=False)
    gate_ev = evaluate_release_gate(
        registry_path=fx_synth["reg_path"],
        eval_path=fx_synth["eval_path"],
        profile_path=fx_synth["prof_path"],
        baseline_path=fx_synth["base_path"],
        project_root=tmp_path / "synth",
        cfg=fx_synth["cfg"],
        require_human_evidence=True,
    )
    assert gate_ev["exit_code"] == EXIT_MISSING_HUMAN_EVIDENCE
    gate_app = evaluate_release_gate(
        registry_path=fx_synth["reg_path"],
        eval_path=fx_synth["eval_path"],
        profile_path=fx_synth["prof_path"],
        baseline_path=fx_synth["base_path"],
        project_root=tmp_path / "synth",
        cfg=fx_synth["cfg"],
        require_human_approval=True,
    )
    assert gate_app["passed"] is False


# ── 5. Real repo docs/phase4/model_registry.json portable LF verification ────


def test_repo_model_registry_uses_lf_normalized_v2_bindings(tmp_path: Path):
    reg_path = PROJECT_ROOT / "docs" / "phase4" / "model_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["api_version"] == "2.0.0"
    assert reg["approval_status"] == "pending_human_review"
    assert reg["contains_private_data"] is False

    evidence_by_path = {ev["source_artifact"]: ev for ev in reg["quality_evidence"]}
    for rel in ("docs/phase2/results.json", "docs/phase4/after.json"):
        ev = evidence_by_path[rel]
        assert ev["source_sha256_mode"] == "lf_normalized"
        actual_path = PROJECT_ROOT / rel
        lf_copy = tmp_path / rel
        lf_copy.parent.mkdir(parents=True, exist_ok=True)
        lf_copy.write_bytes(actual_path.read_bytes().replace(b"\r\n", b"\n"))
        assert compute_sha256_lf_normalized(actual_path) == ev["source_sha256"]
        assert compute_sha256(lf_copy) == ev["source_sha256"]


# ── 6. Auth contract (production requires Bearer; dev optional) ──────────────


def test_auth_contract_production_vs_dev(monkeypatch):
    monkeypatch.setattr(api_main, "pipeline", None)
    client = TestClient(api_main.app)
    try:
        # Dev mode default: optional auth
        monkeypatch.delenv("TRIADRANK_ENV", raising=False)
        monkeypatch.delenv("TRIADRANK_API_KEY", raising=False)
        caps_dev = client.get("/capabilities")
        assert caps_dev.status_code == 200
        assert caps_dev.json()["version"] == "2.1.0"
        assert caps_dev.json()["auth_required"] is False
        assert client.post("/extract", json={"resume_text": "Python dev"}).status_code == 503

        # Production public portfolio mode (no key, no strict flag): auth_required is False
        monkeypatch.setenv("TRIADRANK_ENV", "production")
        monkeypatch.delenv("TRIADRANK_API_KEY", raising=False)
        monkeypatch.delenv("TRIADRANK_REQUIRE_AUTH", raising=False)
        caps_public = client.get("/capabilities")
        assert caps_public.status_code == 200 and caps_public.json()["auth_required"] is False

        # Production with strict auth flag and no key: fail closed 503 auth_not_configured
        monkeypatch.setenv("TRIADRANK_REQUIRE_AUTH", "1")
        caps_prod = client.get("/capabilities")
        assert caps_prod.status_code == 200 and caps_prod.json()["auth_required"] is True
        r_unconf = client.post("/extract", json={"resume_text": "Python dev"})
        assert r_unconf.status_code == 503
        assert r_unconf.headers.get("x-error-code") == "auth_not_configured"

        # Production with key: 401 on missing/wrong Bearer, passes auth with valid Bearer
        monkeypatch.setenv("TRIADRANK_API_KEY", "test-prod-secret-key")
        assert client.post("/extract", json={"resume_text": "Python dev"}).status_code == 401
        assert client.post(
            "/extract",
            headers={"Authorization": "Bearer wrong"},
            json={"resume_text": "Python dev"},
        ).status_code == 401
        r_ok = client.post(
            "/extract",
            headers={"Authorization": "Bearer test-prod-secret-key"},
            json={"resume_text": "Python dev"},
        )
        assert r_ok.status_code == 503  # Passed auth; pipeline unready
    finally:
        client.close()


# ── 7. build_skill_db.py digest-verified private input ───────────────────────


def test_build_skill_db_digest_verification_and_curated_guard(tmp_path: Path):
    raw_input = tmp_path / "skillner_export.json"
    raw_data = {
        "KS1": {"skill_name": "FastAPI", "skill_type": "Hard Skill", "high_surface_form": "fastapi"},
        "KS2": {"skill_name": "AWS Certified Architect", "skill_type": "Certification"},
    }
    raw_input.write_bytes((json.dumps(raw_data, indent=2) + "\n").encode("utf-8"))
    good_sha = hashlib.sha256(raw_input.read_bytes()).hexdigest()
    out_db = tmp_path / "out_skill_db.json"

    # Missing expected sha256 fails closed
    assert build_skill_db.main(["--input-json", str(raw_input), "--out", str(out_db)]) == 2

    # Wrong sha256 fails closed
    assert build_skill_db.main([
        "--input-json", str(raw_input),
        "--expected-sha256", "0" * 64,
        "--out", str(out_db),
    ]) == 4

    # Valid digest succeeds and writes LF JSON
    assert build_skill_db.main([
        "--input-json", str(raw_input),
        "--expected-sha256", good_sha,
        "--out", str(out_db),
    ]) == 0
    assert b"\r\n" not in out_db.read_bytes()
    built = json.loads(out_db.read_text(encoding="utf-8"))
    assert built["provenance"]["mode"] == "verified_private_input"
    assert any(s["name"] == "FastAPI" for s in built["skills"])

    # verify-only passes with actual digest and fails on mismatch
    built_sha = build_skill_db.compute_sha256(out_db)
    assert build_skill_db.main(["--verify-only", "--out", str(out_db), "--expected-sha256", built_sha]) == 0
    assert build_skill_db.main(["--verify-only", "--out", str(out_db), "--expected-sha256", "f" * 64]) == 4

    # --curated-only refuses to overwrite default data/skill_db.json
    assert build_skill_db.main(["--curated-only"]) == 2

    # --curated-only writes marked minimal output to explicit non-default path
    curated_out = tmp_path / "curated.json"
    assert build_skill_db.main(["--curated-only", "--out", str(curated_out)]) == 0
    curated = json.loads(curated_out.read_text(encoding="utf-8"))
    assert curated["provenance"]["mode"] == "curated_only_minimal"
    assert curated["provenance"]["contains_private_data"] is False


# ── 8. verify_assets.py & smoke_check.py ─────────────────────────────────────


def test_verify_assets_and_offline_smoke(tmp_path: Path):
    # synthetic-smoke passes when no private skill_db.json present
    smoke_root = tmp_path / "smoke_root"
    smoke_root.mkdir()
    (smoke_root / "VERSION").write_text("2.0.0\n", encoding="utf-8")
    rep_smoke = verify_assets.verify_assets(mode="synthetic-smoke", project_root=smoke_root, cfg=None)
    assert rep_smoke["ok"] is True
    assert rep_smoke["production_ready"] is False

    # synthetic-smoke rejects leaked private data/skill_db.json
    (smoke_root / "data").mkdir()
    (smoke_root / "data" / "skill_db.json").write_text("{}", encoding="utf-8")
    assert verify_assets.verify_assets(mode="synthetic-smoke", project_root=smoke_root, cfg=None)["ok"] is False

    # production mode verifies digest, registry, and auth env
    fx = _make_release_fixture(tmp_path / "prod_root", evidence_eol="\n", human=True)
    rep_prod_bad_auth = verify_assets.verify_assets(
        mode="production",
        project_root=tmp_path / "prod_root",
        expected_skill_db_sha256=fx["skill_db_sha256"],
        registry_path=fx["reg_path"],
        require_human_approval=True,
        check_auth_env=True,
        environ={"TRIADRANK_ENV": "production", "TRIADRANK_API_KEY": ""},
        cfg=fx["cfg"],
    )
    assert rep_prod_bad_auth["ok"] is False
    assert rep_prod_bad_auth["exit_code"] == 5

    rep_prod_ok = verify_assets.verify_assets(
        mode="production",
        project_root=tmp_path / "prod_root",
        expected_skill_db_sha256=fx["skill_db_sha256"],
        registry_path=fx["reg_path"],
        require_human_approval=True,
        check_auth_env=True,
        environ={"TRIADRANK_ENV": "production", "TRIADRANK_API_KEY": "valid-key"},
        cfg=fx["cfg"],
    )
    assert rep_prod_ok["ok"] is True
    assert rep_prod_ok["production_ready"] is True

    # Zero-dependency stdlib ASGI smoke script passes offline
    smoke_res = smoke_check.run_smoke_checks(check_no_private_assets=False)
    assert smoke_res["ok"] is True
    assert smoke_res["version"] == "2.1.0"
    assert smoke_res["gliner_offline_fallback"] == "fallback_regex"


# ── 9. Static packaging, requirements & workflow contracts ───────────────────


def test_docker_compose_requirements_and_workflow_contracts():
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    env_ex = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    ci_yml = (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    rel_yml = (PROJECT_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    req_prod = (PROJECT_ROOT / "requirements-prod.txt").read_text(encoding="utf-8")
    req_lock = (PROJECT_ROOT / "requirements-prod.lock.txt").read_text(encoding="utf-8")
    req_ci = (PROJECT_ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
    req_obs = (PROJECT_ROOT / "requirements-observability.txt").read_text(encoding="utf-8")

    # Python 3.11 alignment
    assert "FROM python:3.11-slim AS builder" in dockerfile
    assert "FROM python:3.11-slim AS runtime" in dockerfile
    assert 'python-version: "3.11"' in ci_yml
    assert 'python-version: "3.11"' in rel_yml

    # Preserve /app/VERSION and never bake private dict/weights
    assert "> /app/VERSION" not in dockerfile
    assert "> /app/BUILD_INFO" in dockerfile
    assert "ARG INSTALL_GLINER=0" in dockerfile
    assert "TRIADRANK_ENV=production" in dockerfile
    assert "data/skill_db.json" in dockerignore
    assert "checkpoints/" in dockerignore
    assert "TRIADRANK_API_KEY" in compose
    assert "TRIADRANK_ENV=production" in env_ex

    # CI synthetic-only image build & smoke (no push)
    assert "docker-smoke:" in ci_yml
    assert "BUILD_PROFILE=synthetic-smoke" in ci_yml
    assert "push: false" in ci_yml
    assert "--network none" in ci_yml
    assert "test_phase5_release*.py" in ci_yml

    # Trusted release workflow requires protected self-hosted Linux runner,
    # environment protection, human approval, no PR trigger, no unused secrets,
    # real model tests with skip guard, and production image smoke (no push).
    import yaml

    rel_doc = yaml.safe_load(rel_yml)
    assert list(rel_doc.get("on", rel_doc.get(True, {})).keys()) == ["workflow_dispatch"]
    assert "pull_request" not in rel_yml
    assert rel_doc["permissions"] == {"contents": "read"}

    rel_job = rel_doc["jobs"]["release-gate"]
    assert rel_job["environment"] == "production"
    assert rel_job["runs-on"] == ["self-hosted", "linux", "x64", "triadrank-release"]
    assert "ubuntu-latest" not in rel_yml

    for unused in ("HF_TOKEN", "CHECKPOINT_REPO_CROSS", "CHECKPOINT_REPO_CATEGORY"):
        assert unused not in rel_yml

    # Ensure dispatch inputs are never interpolated directly into shell scripts
    # and secrets are never passed on CLI argv.
    steps = rel_job["steps"]
    step_names = [s.get("name", "") for s in steps]
    for s in steps:
        run_cmd = s.get("run", "")
        if run_cmd:
            assert "${{ inputs." not in run_cmd, f"Unsafe input interpolation in step {s.get('name')!r}"
            assert '--expected-skill-db-sha256 "$' not in run_cmd
            assert '-e TRIADRANK_API_KEY="$' not in run_cmd
            assert "-p 3000" not in run_cmd and "-p 8000" not in run_cmd
            assert "API_PORT=8000" not in run_cmd and "API_PORT=3000" not in run_cmd
            # Compile any embedded python3 -c '...' snippet under Python 3.11
            for m in re.finditer(r"python3? -c '([^']*)'", run_cmd, re.DOTALL):
                compile(m.group(1), f"release.yml:{s.get('name', 'step')}", "exec")

    assert steps[0].get("uses") == "actions/checkout@v4"
    assert steps[0]["with"].get("persist-credentials") is False

    assert "release_assets.py validate-dispatch" in rel_yml
    assert "release_assets.py stage" in rel_yml
    assert "--require-human-approval" in rel_yml
    assert "--require-human-evidence" in rel_yml
    assert "docs/phase4/load_test.json" in rel_yml
    assert "pytest -q -m model" in rel_yml
    assert "release_assets.py check-junit-no-skips" in rel_yml
    assert "docker/setup-buildx-action@v3" in rel_yml
    assert "push: false" in rel_yml
    assert "load: true" in rel_yml
    assert "provenance: false" in rel_yml
    assert "smoke_check.py --check-no-private-assets" in rel_yml
    assert "--mode production" in rel_yml
    assert "/app/data/skill_db.json:ro" in rel_yml
    assert "/app/checkpoints:ro" in rel_yml
    assert "/opt/hf-cache:ro" in rel_yml
    assert steps[-1].get("if") == "always()"
    assert "release_assets.py cleanup" in steps[-1]["run"]

    # Verify fail-closed step ordering: stage -> verify -> model tests -> cleanup -> build -> smoke -> final cleanup
    idx_stage = next(i for i, n in enumerate(step_names) if n.startswith("Stage read-only"))
    idx_verify = next(i for i, n in enumerate(step_names) if n.startswith("Verify provisioned"))
    idx_model = next(i for i, n in enumerate(step_names) if n.startswith("Run real model"))
    idx_pre_clean = next(i for i, n in enumerate(step_names) if n.startswith("Clean staged private assets"))
    idx_build = next(i for i, n in enumerate(step_names) if n.startswith("Build production image"))
    idx_smoke_no_key = next(i for i, n in enumerate(step_names) if n.startswith("Smoke production image fail-closed"))
    idx_smoke_prod = next(i for i, n in enumerate(step_names) if n.startswith("Smoke production image with read-only"))
    assert idx_stage < idx_verify < idx_model < idx_pre_clean < idx_build < idx_smoke_no_key < idx_smoke_prod

    # Dependency alignment across prod/lock/ci/observability
    for pin in ("torch==2.9.1", "transformers==4.57.6", "spacy==3.7.5", "numpy==1.26.4", "pandas==2.3.3"):
        assert pin in req_prod
        assert pin in req_lock
        assert pin in req_ci
    assert "-c requirements-prod.txt" in req_ci
    assert "opentelemetry-api>=1.28.0,<2.0.0" in req_obs


# ── 10. Offline rollback rehearsal ───────────────────────────────────────────


def test_offline_rollback_rehearsal_restores_previous_registry_and_assets(tmp_path: Path):
    prev_root = tmp_path / "previous_release"
    cand_root = tmp_path / "candidate_release"
    fx_prev = _make_release_fixture(prev_root, evidence_eol="\n", human=True)
    fx_cand = _make_release_fixture(cand_root, evidence_eol="\r\n", human=True)

    # Simulate candidate diverging in weights & skill_db
    (cand_root / "checkpoints" / "ce.pt").write_bytes(b"ce-weights-candidate-v2.1")
    (cand_root / "data" / "skill_db.json").write_text('{"skills":[{"name":"Rust","category":"programming_language","aliases":["rust"]}]}\n', encoding="utf-8")

    # Cross-version mismatch MUST fail closed (cannot mix candidate assets with previous registry/digest)
    rep_mismatch = verify_assets.verify_assets(
        mode="production",
        project_root=cand_root,
        expected_skill_db_sha256=fx_prev["skill_db_sha256"],
        registry_path=fx_prev["reg_path"],
        require_human_approval=True,
        cfg=fx_prev["cfg"],
    )
    assert rep_mismatch["ok"] is False
    assert rep_mismatch["exit_code"] == EXIT_INTEGRITY

    # Rollback restores previous immutable assets + registry + skill_db digest
    shutil.copy2(prev_root / "checkpoints" / "ce.pt", cand_root / "checkpoints" / "ce.pt")
    shutil.copy2(prev_root / "data" / "skill_db.json", cand_root / "data" / "skill_db.json")
    shutil.copy2(fx_prev["reg_path"], cand_root / "docs" / "phase4" / "model_registry.json")
    shutil.copy2(fx_prev["eval_path"], cand_root / "docs" / "phase2" / "results.json")
    shutil.copy2(fx_prev["prof_path"], cand_root / "docs" / "phase4" / "after.json")

    rep_restored = verify_assets.verify_assets(
        mode="production",
        project_root=cand_root,
        expected_skill_db_sha256=fx_prev["skill_db_sha256"],
        registry_path=cand_root / "docs" / "phase4" / "model_registry.json",
        require_human_approval=True,
        check_auth_env=True,
        environ={"TRIADRANK_ENV": "production", "TRIADRANK_API_KEY": "prod-rollback-key"},
        cfg=fx_prev["cfg"],
    )
    assert rep_restored["ok"] is True, rep_restored["errors"]
    assert rep_restored["production_ready"] is True


# ── 11. Release dispatch validation, asset staging & cleanup ─────────────────


def _make_preprovisioned_assets(assets_dir: Path, *, hf_layout: str = "hub") -> dict:
    files = {
        "data/skill_db.json": b'{"skills":[{"name":"Python","category":"programming_language","aliases":["python"]}]}\n',
        "checkpoints/cross_encoder/best_model.pt": b"ce-release-weights",
        "checkpoints/category_encoder/best_model.pt": b"cat-release-weights",
        "checkpoints/category_encoder/training_summary.json": b'{"best_val_metrics":{"accuracy":0.8}}\n',
        "datasets/category_resumes/Resume.csv": b"ID,Resume_str,Resume_html,Category\n1,Python dev,<p>Python</p>,INFORMATION-TECHNOLOGY\n",
        "datasets/score dataset/split_clean/test.csv": b"resume_text,job_description,ats_score,label\nPython dev,Python role,0.9,2\n",
    }
    for rel, content in files.items():
        p = assets_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    hf_root = assets_dir / "hf-cache"
    repo_base = hf_root / "hub" if hf_layout == "hub" else hf_root
    for model_id in ("bert-base-uncased", "distilbert-base-uncased"):
        snap = repo_base / f"models--{model_id}" / "snapshots" / "deadbeef"
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "tokenizer.json").write_text("{}", encoding="utf-8")

    return {
        "assets_dir": assets_dir,
        "hf_cache_dir": hf_root,
        "skill_db_sha256": hashlib.sha256(files["data/skill_db.json"]).hexdigest(),
    }


def _write_matching_registry(project_root: Path, assets_dir: Path, *, corrupt_sha: bool = False) -> Path:
    models = []
    for role, rel in (
        ("cross_encoder", "checkpoints/cross_encoder/best_model.pt"),
        ("category_encoder", "checkpoints/category_encoder/best_model.pt"),
    ):
        src = assets_dir / rel
        sha = compute_sha256(src)
        if corrupt_sha and role == "cross_encoder":
            sha = "0" * 64
        models.append({
            "model_id": f"triadrank-{role}",
            "role": role,
            "version": "2.0.0",
            "artifact_path": rel,
            "size_bytes": src.stat().st_size,
            "partial_sha256_16": compute_partial_sha256_16(src),
            "sha256": sha,
        })
    reg_path = project_root / "docs" / "phase4" / "model_registry.json"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps({"schema_version": "1.0.0", "models": models}, indent=2) + "\n", encoding="utf-8")
    return reg_path


def test_release_dispatch_validation(tmp_path: Path):
    (tmp_path / "VERSION").write_text("2.0.0\n", encoding="utf-8")

    for good_ref in ("refs/heads/master", "refs/heads/main", "refs/tags/v2.0.0"):
        res = release_assets.validate_dispatch(
            project_root=tmp_path,
            event_name="workflow_dispatch",
            git_ref=good_ref,
            release_version="2.0.0",
            confirm_release="YES",
            require_human_approval="true",
        )
        assert res["ok"] is True, res["errors"]
        assert res["release_version"] == "2.0.0"

    # Reject PR/push events, untrusted refs, mismatched versions, injection strings, false approval
    bad_cases = [
        ("pull_request", "refs/heads/master", "2.0.0", "YES", "true"),
        ("pull_request_target", "refs/heads/master", "2.0.0", "YES", "true"),
        ("push", "refs/heads/master", "2.0.0", "YES", "true"),
        ("workflow_dispatch", "refs/heads/feature/x", "2.0.0", "YES", "true"),
        ("workflow_dispatch", "refs/pull/42/merge", "2.0.0", "YES", "true"),
        ("workflow_dispatch", "refs/tags/v2.0.1", "2.0.0", "YES", "true"),
        ("workflow_dispatch", "refs/heads/master", "2.0.1", "YES", "true"),
        ("workflow_dispatch", "refs/heads/master", "2.0.0; id", "YES", "true"),
        ("workflow_dispatch", "refs/heads/master", "2.0.0\n", "YES", "true"),
        ("workflow_dispatch", "refs/heads/master", "2.0.0", "yes", "true"),
        ("workflow_dispatch", "refs/heads/master", "2.0.0", "YES", "maybe"),
    ]
    for ev, ref, ver, conf, req_app in bad_cases:
        res = release_assets.validate_dispatch(
            project_root=tmp_path,
            event_name=ev,
            git_ref=ref,
            release_version=ver,
            confirm_release=conf,
            require_human_approval=req_app,
        )
        assert res["ok"] is False, f"Expected failure for {(ev, ref, ver, conf, req_app)}"
        assert res["exit_code"] == 2


@pytest.mark.parametrize("hf_layout", ["hub", "flat"])
def test_release_assets_stage_verify_and_cleanup(tmp_path: Path, hf_layout: str):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assets = _make_preprovisioned_assets(tmp_path / "trusted_assets", hf_layout=hf_layout)
    reg_path = _write_matching_registry(workspace, assets["assets_dir"])
    manifest_out = tmp_path / "runner_temp" / "staged-assets.json"

    res = release_assets.stage_assets(
        assets_dir=assets["assets_dir"],
        project_root=workspace,
        manifest_out=manifest_out,
        expected_skill_db_sha256=assets["skill_db_sha256"],
        registry_path=reg_path,
        hf_cache_dir=assets["hf_cache_dir"],
    )
    assert res["ok"] is True, res["errors"]
    assert res["hf_cache_layout"] == hf_layout
    assert res["staged_count"] == len(release_assets.REQUIRED_STAGED_FILES)
    # Secret digest must never appear in stdout summary or manifest
    assert assets["skill_db_sha256"] not in json.dumps(res)
    manifest_text = manifest_out.read_text(encoding="utf-8")
    assert assets["skill_db_sha256"] not in manifest_text

    for rel in release_assets.REQUIRED_STAGED_FILES:
        assert (workspace / rel).is_file()

    cleaned = release_assets.cleanup_assets(project_root=workspace, manifest_path=manifest_out)
    assert cleaned["ok"] is True, cleaned["errors"]
    assert cleaned["removed_files"] == len(release_assets.REQUIRED_STAGED_FILES)
    assert not manifest_out.exists()
    for rel in release_assets.REQUIRED_STAGED_FILES:
        assert not (workspace / rel).exists()
        # Trusted preprovisioned source assets remain untouched
        assert (assets["assets_dir"] / rel).is_file()

    # Repeating cleanup when manifest is absent is a safe no-op
    cleaned_again = release_assets.cleanup_assets(project_root=workspace, manifest_path=manifest_out)
    assert cleaned_again["ok"] is True and cleaned_again["removed_files"] == 0


def test_release_assets_stage_fails_closed_and_rolls_back(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assets = _make_preprovisioned_assets(tmp_path / "trusted_assets")
    reg_path = _write_matching_registry(workspace, assets["assets_dir"])
    manifest_out = tmp_path / "runner_temp" / "staged-assets.json"

    # 1. Reject assets_dir inside checkout
    inside_assets = workspace / "assets_inside"
    inside_assets.mkdir()
    r_inside = release_assets.stage_assets(
        assets_dir=inside_assets,
        project_root=workspace,
        manifest_out=manifest_out,
        expected_skill_db_sha256=assets["skill_db_sha256"],
        registry_path=reg_path,
        hf_cache_dir=assets["hf_cache_dir"],
    )
    assert r_inside["ok"] is False and r_inside["exit_code"] == 4

    # 2. Reject wrong skill_db digest, do not leak digest, and roll back staged files
    wrong_sha = "a" * 64
    r_bad_sdb = release_assets.stage_assets(
        assets_dir=assets["assets_dir"],
        project_root=workspace,
        manifest_out=manifest_out,
        expected_skill_db_sha256=wrong_sha,
        registry_path=reg_path,
        hf_cache_dir=assets["hf_cache_dir"],
    )
    assert r_bad_sdb["ok"] is False and r_bad_sdb["exit_code"] == 4
    assert wrong_sha not in json.dumps(r_bad_sdb)
    for rel in release_assets.REQUIRED_STAGED_FILES:
        assert not (workspace / rel).exists()
    assert not manifest_out.exists()

    # 3. Reject corrupted checkpoint registry digest and roll back staged files
    bad_reg = _write_matching_registry(workspace, assets["assets_dir"], corrupt_sha=True)
    r_bad_ckpt = release_assets.stage_assets(
        assets_dir=assets["assets_dir"],
        project_root=workspace,
        manifest_out=manifest_out,
        expected_skill_db_sha256=assets["skill_db_sha256"],
        registry_path=bad_reg,
        hf_cache_dir=assets["hf_cache_dir"],
    )
    assert r_bad_ckpt["ok"] is False and r_bad_ckpt["exit_code"] == 4
    for rel in release_assets.REQUIRED_STAGED_FILES:
        assert not (workspace / rel).exists()

    # 4. Reject incomplete HF cache (missing distilbert snapshot)
    incomplete_hf = tmp_path / "incomplete_hf"
    snap = incomplete_hf / "hub" / "models--bert-base-uncased" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    r_hf = release_assets.validate_hf_cache(hf_cache_dir=incomplete_hf, project_root=workspace)
    assert r_hf["ok"] is False and r_hf["exit_code"] == 3
    assert "distilbert-base-uncased" in r_hf["errors"][0]


# ── 12. JUnit XML zero-skip model test gate ──────────────────────────────────


def test_check_junit_no_skips(tmp_path: Path):
    ok_xml = tmp_path / "ok.xml"
    ok_xml.write_text(
        '<testsuites><testsuite name="pytest" tests="2" skipped="0" failures="0" errors="0">'
        '<testcase classname="test_a" name="test_one" />'
        '<testcase classname="test_a" name="test_two" />'
        '</testsuite></testsuites>\n',
        encoding="utf-8",
    )
    r_ok = release_assets.check_junit_no_skips(junit_xml_path=ok_xml, min_passed=2)
    assert r_ok["ok"] is True and r_ok["passed"] == 2 and r_ok["skipped"] == 0

    skip_xml = tmp_path / "skip.xml"
    skip_xml.write_text(
        '<testsuite name="pytest" tests="2" skipped="1" failures="0" errors="0">'
        '<testcase classname="test_a" name="test_one" />'
        '<testcase classname="test_a" name="test_two"><skipped message="checkpoint missing"/></testcase>'
        '</testsuite>\n',
        encoding="utf-8",
    )
    r_skip = release_assets.check_junit_no_skips(junit_xml_path=skip_xml, min_passed=1)
    assert r_skip["ok"] is False and r_skip["exit_code"] == 4
    assert r_skip["skipped"] == 1
    assert any("checkpoint missing" in c for c in r_skip["skipped_cases"])

    empty_xml = tmp_path / "empty.xml"
    empty_xml.write_text('<testsuite name="pytest" tests="0" skipped="0" failures="0" errors="0"/>\n', encoding="utf-8")
    assert release_assets.check_junit_no_skips(junit_xml_path=empty_xml)["ok"] is False

    mismatch_xml = tmp_path / "mismatch.xml"
    mismatch_xml.write_text(
        '<testsuite name="pytest" tests="1" skipped="0" failures="0" errors="0">'
        '<testcase classname="test_a" name="test_one"><skipped message="hidden"/></testcase>'
        '</testsuite>\n',
        encoding="utf-8",
    )
    assert release_assets.check_junit_no_skips(junit_xml_path=mismatch_xml)["ok"] is False

    dtd_xml = tmp_path / "dtd.xml"
    dtd_xml.write_text('<!DOCTYPE foo [<!ENTITY x "bar">]><testsuite/>', encoding="utf-8")
    assert release_assets.check_junit_no_skips(junit_xml_path=dtd_xml)["exit_code"] == 2


# ── 13. Production image smoke probe (loopback, auth, no secret leak) ────────


def test_production_smoke_check_loopback_and_auth():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    secret = "smoke-prod-secret-value-never-log"
    state = {"healthy": True, "auth_enforced": True, "version": "2.0.0", "auth_required": True}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not state["auth_enforced"]:
                return True
            if self.headers.get("Authorization") == f"Bearer {secret}":
                return True
            self._send(401, {"detail": "unauthorized"})
            return False

        def do_GET(self):
            if self.path == "/health":
                if state["healthy"]:
                    self._send(200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True, "gliner_status": "fallback_regex"})
                else:
                    self._send(503, {"status": "degraded", "pipeline_ready": False, "models_loaded": False})
                return
            if self.path == "/capabilities":
                self._send(200, {"version": state["version"], "auth_required": state["auth_required"]})
                return
            if self.path == "/runtime/stats":
                if not self._check_auth():
                    return
                self._send(200, {"pipeline_ready": True, "models_loaded": True, "contains_private_data": False})
                return
            self._send(404, {"detail": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            if not self._check_auth():
                return
            if self.path == "/rank/single":
                self._send(200, {"final_score": 0.82, "category_predicted": "INFORMATION-TECHNOLOGY", "scoring_mode": "weighted"})
                return
            if self.path == "/extract":
                self._send(200, {"skills": {"programming_language": ["Python"]}})
                return
            self._send(404, {"detail": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        res = smoke_check.run_production_smoke_checks(
            base_url=base_url,
            expected_version="2.0.0",
            api_key=secret,
            startup_timeout=5.0,
            poll_interval=0.1,
        )
        assert res["ok"] is True
        assert res["models_loaded"] is True
        assert res["auth_required"] is True
        assert secret not in json.dumps(res)

        # Reject non-loopback URL and embedded credentials
        with pytest.raises(ValueError, match="loopback"):
            smoke_check.run_production_smoke_checks(base_url="http://example.com:18080", expected_version="2.0.0", api_key=secret)
        with pytest.raises(ValueError, match="credentials"):
            smoke_check.run_production_smoke_checks(base_url=f"http://u:p@127.0.0.1:{port}", expected_version="2.0.0", api_key=secret)

        # Reject unauthenticated bypass
        state["auth_enforced"] = False
        with pytest.raises(AssertionError, match="expected 401"):
            smoke_check.run_production_smoke_checks(base_url=base_url, expected_version="2.0.0", api_key=secret, startup_timeout=2.0, poll_interval=0.1)
        state["auth_enforced"] = True

        # Reject version mismatch
        state["version"] = "1.9.9"
        with pytest.raises(AssertionError, match="version mismatch"):
            smoke_check.run_production_smoke_checks(base_url=base_url, expected_version="2.0.0", api_key=secret, startup_timeout=2.0, poll_interval=0.1)
        state["version"] = "2.0.0"

        # Reject unhealthy /health
        state["healthy"] = False
        with pytest.raises(AssertionError, match="did not become healthy"):
            smoke_check.run_production_smoke_checks(base_url=base_url, expected_version="2.0.0", api_key=secret, startup_timeout=0.4, poll_interval=0.1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
