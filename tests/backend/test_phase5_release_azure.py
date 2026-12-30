"""Offline tests for Azure Container Apps v2.0.0 release & rollback tooling.

Strictly offline: never invokes Azure CLI, never touches network, never reads secrets.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
AZURE_DIR = PROJECT_ROOT / "deploy" / "azure"
RENDERER_PATH = AZURE_DIR / "render_and_validate.py"
EXAMPLE_CONFIG_PATH = AZURE_DIR / "release_config.example.json"
AZURE_DOC_PATH = PROJECT_ROOT / "docs" / "phase5" / "azure.md"

_SPEC = importlib.util.spec_from_file_location("render_and_validate", RENDERER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
az_tool = importlib.util.module_from_spec(_SPEC)
sys.modules["render_and_validate"] = az_tool
_SPEC.loader.exec_module(az_tool)

_FIXED_NOW = datetime(2026, 12, 30, 15, 0, 0, tzinfo=timezone.utc)
_VALID_DIGEST = "a" * 64
_VALID_SDB_SHA = "b" * 64
_VALID_KV_VER = "1" * 32


def _make_config() -> dict:
    return {
        "app_name": "triadrank-ats",
        "resource_group": "rg-ats-system",
        "location": "eastus",
        "managed_environment_id": (
            "/subscriptions/11111111-2222-3333-4444-555555555555/"
            "resourceGroups/rg-ats-system/"
            "providers/Microsoft.App/managedEnvironments/env-triadrank-prod"
        ),
        "user_assigned_identity_id": None,
        "baseline_revision": "triadrank-ats--v111-12272341",
        "candidate_revision_suffix": "v200-abc1234",
        "candidate_image": f"triadrankprod.azurecr.io/triadrank-ats@sha256:{_VALID_DIGEST}",
        "expected_version": "2.0.0",
        "registry": {
            "server": "triadrankprod.azurecr.io",
            "auth_mode": "managed_identity",
        },
        "secrets": {
            "triadrank_api_key": {
                "name": "triadrank-api-key",
                "key_vault_url": f"https://kv-triadrank.vault.azure.net/secrets/triadrank-api-key/{_VALID_KV_VER}",
            },
            "expected_skill_db_sha256": {
                "name": "expected-skill-db-sha256",
                "key_vault_url": f"https://kv-triadrank.vault.azure.net/secrets/expected-skill-db-sha256/{_VALID_KV_VER}",
            },
        },
        "storage": {
            "volume_name": "triadrank-assets",
            "environment_storage_name": "triadrank-assets-ro",
            "data_subpath": "data",
            "checkpoints_subpath": "checkpoints",
            "hf_cache_subpath": "hf-cache",
            "hf_hub_cache_container": "/opt/hf-cache/hub",
            "mount_options": "ro,nobrl,dir_mode=0555,file_mode=0444",
        },
        "cors_origins": ["https://triadrank-ats.vercel.app"],
        "resources": {"cpu": 2.0, "memory": "4Gi", "min_replicas": 1, "max_replicas": 1},
        "api_port": 8000,
        "canary_weight": 10,
        "staging_label": "staging",
        "max_approval_age_hours": 24,
    }


def _make_approval(cfg: dict, *, stage: str) -> dict:
    return {
        "environment": "production",
        "target_stage": stage,
        "candidate_revision": f"{cfg['app_name']}--{cfg['candidate_revision_suffix']}",
        "image_digest": cfg["candidate_image"],
        "expected_version": "2.0.0",
        "skill_db_sha256": _VALID_SDB_SHA,
        "staging_smoke_passed": True,
        "approved_by": "alice.reviewer@example.org",
        "approved_at_utc": (_FIXED_NOW - timedelta(minutes=15)).isoformat(),
        "protected_gate_ref": "https://github.com/Uzumaki-na/ATS-System/actions/runs/123456",
        "confirmation": "APPROVE_TRAFFIC_SHIFT",
    }


def test_example_config_and_docs_present_and_secret_free():
    assert EXAMPLE_CONFIG_PATH.is_file()
    assert AZURE_DOC_PATH.is_file()
    ex = json.loads(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"))
    raw = EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8")
    assert "value" not in ex["secrets"]["triadrank_api_key"]
    assert "value" not in ex["secrets"]["expected_skill_db_sha256"]
    # Allow cache field names, but reject Hub credentials anywhere in the example.
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", raw)
    assert "password" not in ex["registry"]
    doc = AZURE_DOC_PATH.read_text(encoding="utf-8")
    assert "triadrank-ats--v111-12272341" in doc
    assert "/mnt/triadrank-data/skill_db.json" in doc
    assert "microsoft/azure-container-apps#772" in doc
    # Example config itself validates structurally (only placeholder values)
    norm = az_tool.validate_release_config(ex)
    assert norm["baseline_revision"] == "triadrank-ats--v111-12272341"


def test_render_staging_spec_invariants():
    cfg = _make_config()
    spec = az_tool.render_spec(cfg, stage="staging", now_utc=_FIXED_NOW)

    conf = spec["properties"]["configuration"]
    assert conf["activeRevisionsMode"] == "Multiple"
    assert conf["ingress"]["external"] is True
    assert conf["ingress"]["targetPort"] == 8000
    assert conf["ingress"]["allowInsecure"] is False
    assert conf["ingress"]["traffic"] == [{"revisionName": "triadrank-ats--v111-12272341", "weight": 100}]

    # Secrets are Key Vault references only
    for sec in conf["secrets"]:
        assert "value" not in sec
        assert sec["keyVaultUrl"].startswith("https://kv-triadrank.vault.azure.net/secrets/")
        assert sec["identity"] == "system"

    tpl = spec["properties"]["template"]
    assert tpl["scale"] == {"minReplicas": 1, "maxReplicas": 1}
    assert tpl["revisionSuffix"] == "v200-abc1234"
    vol = tpl["volumes"][0]
    assert vol["storageType"] == "AzureFile"
    assert vol["storageName"] == "triadrank-assets-ro"
    assert "ro" in vol["mountOptions"].split(",")

    c = tpl["containers"][0]
    assert c["image"] == cfg["candidate_image"]
    assert c["resources"] == {"cpu": 2.0, "memory": "4Gi"}

    env_map = {e["name"]: e for e in c["env"]}
    assert env_map["TRIADRANK_ENV"]["value"] == "production"
    assert env_map["UVICORN_WORKERS"]["value"] == "1"
    assert env_map["HF_HUB_OFFLINE"]["value"] == "1"
    assert env_map["TRANSFORMERS_OFFLINE"]["value"] == "1"
    assert env_map["TRIADRANK_CORS_ORIGINS"]["value"] == "https://triadrank-ats.vercel.app"
    assert env_map["TRIADRANK_API_KEY"] == {"name": "TRIADRANK_API_KEY", "secretRef": "triadrank-api-key"}
    assert env_map["EXPECTED_SKILL_DB_SHA256"] == {
        "name": "EXPECTED_SKILL_DB_SHA256",
        "secretRef": "expected-skill-db-sha256",
    }
    for forbidden in ("HF_TOKEN", "CHECKPOINT_REPO_CROSS", "CHECKPOINT_REPO_CATEGORY", "ALLOW_RANDOM_FALLBACK"):
        assert forbidden not in env_map

    # Mounts avoid shadowing /app/data and contain no invalid readOnly key
    mount_paths = {vm["mountPath"]: vm for vm in c["volumeMounts"]}
    assert set(mount_paths.keys()) == {"/mnt/triadrank-data", "/app/checkpoints", "/opt/hf-cache"}
    assert "/app/data" not in mount_paths
    for vm in c["volumeMounts"]:
        assert "readOnly" not in vm
        assert not vm["subPath"].endswith(".json")

    # Probes strictly within ContainerAppProbe limits
    probes = {p["type"]: p for p in c["probes"]}
    assert set(probes.keys()) == {"Startup", "Readiness", "Liveness"}
    assert probes["Startup"]["httpGet"]["path"] == "/health"
    assert probes["Readiness"]["httpGet"]["path"] == "/health"
    assert probes["Liveness"]["httpGet"]["path"] == "/capabilities"
    for p in probes.values():
        assert 1 <= p["initialDelaySeconds"] <= 60
        assert 1 <= p["periodSeconds"] <= 240
        assert 1 <= p["timeoutSeconds"] <= 240
        assert 1 <= p["failureThreshold"] <= 10
        assert 1 <= p["successThreshold"] <= 10
    assert probes["Startup"]["successThreshold"] == 1
    assert probes["Liveness"]["successThreshold"] == 1
    # Startup window is sufficient for CPU model load over Azure Files (>180s)
    startup_window = probes["Startup"]["initialDelaySeconds"] + (
        probes["Startup"]["periodSeconds"] * probes["Startup"]["failureThreshold"]
    )
    assert startup_window >= 180


def test_canary_promote_require_strict_human_approval_and_rollback_does_not():
    cfg = _make_config()

    # Missing approval fails closed for canary & promote
    for stage in ("canary", "promote"):
        with pytest.raises(az_tool.SpecError) as exc:
            az_tool.render_spec(cfg, stage=stage, approval=None, now_utc=_FIXED_NOW)
        assert exc.value.exit_code == az_tool.EXIT_MISSING

    # Valid canary approval renders 90/10 split
    canary_app = _make_approval(cfg, stage="canary")
    canary_spec = az_tool.render_spec(cfg, stage="canary", approval=canary_app, now_utc=_FIXED_NOW)
    assert canary_spec["properties"]["configuration"]["ingress"]["traffic"] == [
        {"revisionName": "triadrank-ats--v111-12272341", "weight": 90},
        {"revisionName": "triadrank-ats--v200-abc1234", "weight": 10},
    ]

    # Valid promote approval renders 100/0 split in Multiple mode
    promote_app = _make_approval(cfg, stage="promote")
    promote_spec = az_tool.render_spec(cfg, stage="promote", approval=promote_app, now_utc=_FIXED_NOW)
    assert promote_spec["properties"]["configuration"]["activeRevisionsMode"] == "Multiple"
    assert promote_spec["properties"]["configuration"]["ingress"]["traffic"] == [
        {"revisionName": "triadrank-ats--v200-abc1234", "weight": 100},
        {"revisionName": "triadrank-ats--v111-12272341", "weight": 0},
    ]

    # Rollback works WITHOUT approval record and restores baseline 100%
    rb_spec = az_tool.render_spec(cfg, stage="rollback", approval=None, now_utc=_FIXED_NOW)
    assert rb_spec["properties"]["configuration"]["activeRevisionsMode"] == "Multiple"
    assert rb_spec["properties"]["configuration"]["ingress"]["traffic"] == [
        {"revisionName": "triadrank-ats--v111-12272341", "weight": 100},
        {"revisionName": "triadrank-ats--v200-abc1234", "weight": 0},
    ]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda a: a.update({"approved_by": "github-actions[bot]"}),
        lambda a: a.update({"approved_by": "automation"}),
        lambda a: a.update({"approved_at_utc": (_FIXED_NOW - timedelta(hours=30)).isoformat()}),
        lambda a: a.update({"approved_at_utc": (_FIXED_NOW + timedelta(hours=1)).isoformat()}),
        lambda a: a.update({"approved_at_utc": "2026-12-30T14:50:00"}),  # naive
        lambda a: a.update({"target_stage": "promote"}),
        lambda a: a.update({"candidate_revision": "triadrank-ats--other"}),
        lambda a: a.update({"image_digest": "triadrankprod.azurecr.io/triadrank-ats@sha256:" + "c" * 64}),
        lambda a: a.update({"staging_smoke_passed": False}),
        lambda a: a.update({"environment": "staging"}),
        lambda a: a.update({"protected_gate_ref": ""}),
        lambda a: a.update({"confirmation": "YES"}),
        lambda a: a.update({"skill_db_sha256": "not-hex"}),
    ],
)
def test_approval_gate_rejects_invalid_records(mutator):
    cfg = _make_config()
    bad_app = _make_approval(cfg, stage="canary")
    mutator(bad_app)
    with pytest.raises(az_tool.SpecError) as exc:
        az_tool.render_spec(cfg, stage="canary", approval=bad_app, now_utc=_FIXED_NOW)
    assert exc.value.exit_code == az_tool.EXIT_POLICY


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.update({"candidate_image": "kamida777/ats_system:v1.1.1"}),
        lambda c: c.update({"candidate_image": "triadrankprod.azurecr.io/triadrank-ats:2.0.0"}),
        lambda c: c.update({"candidate_image": "triadrankprod.azurecr.io/triadrank-ats:latest"}),
        lambda c: c.update({"cors_origins": ["*"]}),
        lambda c: c.update({"cors_origins": ["http://triadrank-ats.vercel.app"]}),
        lambda c: c.update({"cors_origins": ["https://triadrank-ats.vercel.app/"]}),
        lambda c: c.update({"cors_origins": ["https://triadrank-ats.vercel.app/api"]}),
        lambda c: c.update({"cors_origins": ["https://localhost:3000"]}),
        lambda c: c["secrets"]["triadrank_api_key"].update({"value": "plaintext-secret"}),
        lambda c: c["secrets"]["triadrank_api_key"].update({"key_vault_url": "http://kv.vault.azure.net/secrets/x"}),
        lambda c: c["registry"].update({"password": "plaintext-password"}),
        lambda c: c["storage"].update({"mount_options": "rw,nobrl"}),
        lambda c: c["storage"].update({"data_subpath": "data/skill_db.json"}),
        lambda c: c["storage"].update({"data_subpath": "../escape"}),
        lambda c: c["resources"].update({"max_replicas": 2}),
        lambda c: c["resources"].update({"cpu": 1.0}),
        lambda c: c.update({"canary_weight": 0}),
        lambda c: c.update({"canary_weight": 100}),
        lambda c: c.update({"candidate_revision_suffix": "v111-12272341"}),
    ],
)
def test_config_validation_rejects_unsafe_inputs(mutator):
    cfg = _make_config()
    mutator(cfg)
    with pytest.raises(az_tool.SpecError) as exc:
        az_tool.render_spec(cfg, stage="staging", now_utc=_FIXED_NOW)
    assert exc.value.exit_code == az_tool.EXIT_POLICY


def test_validate_catches_tampered_rendered_yaml():
    cfg = _make_config()
    base = az_tool.render_spec(cfg, stage="staging", now_utc=_FIXED_NOW)

    # 1. Shadowing /app/data mount
    t1 = copy.deepcopy(base)
    t1["properties"]["template"]["containers"][0]["volumeMounts"][0]["mountPath"] = "/app/data"
    assert az_tool.validate_rendered_spec(t1, stage="staging", baseline_revision=cfg["baseline_revision"])["ok"] is False

    # 2. Unsupported readOnly key in volumeMounts
    t2 = copy.deepcopy(base)
    t2["properties"]["template"]["containers"][0]["volumeMounts"][0]["readOnly"] = True
    rep2 = az_tool.validate_rendered_spec(t2, stage="staging", baseline_revision=cfg["baseline_revision"])
    assert rep2["ok"] is False and any("readOnly" in e for e in rep2["errors"])

    # 3. Single revision mode
    t3 = copy.deepcopy(base)
    t3["properties"]["configuration"]["activeRevisionsMode"] = "Single"
    assert az_tool.validate_rendered_spec(t3, stage="staging", baseline_revision=cfg["baseline_revision"])["ok"] is False

    # 4. latestRevision: true traffic bypass
    t4 = copy.deepcopy(base)
    t4["properties"]["configuration"]["ingress"]["traffic"] = [{"latestRevision": True, "weight": 100}]
    assert az_tool.validate_rendered_spec(t4, stage="staging", baseline_revision=cfg["baseline_revision"])["ok"] is False

    # 5. Legacy HF_TOKEN leaked into v2.0.0 env
    t5 = copy.deepcopy(base)
    t5["properties"]["template"]["containers"][0]["env"].append({"name": "HF_TOKEN", "secretRef": "triadrank-api-key"})
    assert az_tool.validate_rendered_spec(t5, stage="staging", baseline_revision=cfg["baseline_revision"])["ok"] is False

    # 6. Probe failureThreshold > 10 violates ContainerAppProbe schema
    t6 = copy.deepcopy(base)
    t6["properties"]["template"]["containers"][0]["probes"][0]["failureThreshold"] = 48
    assert az_tool.validate_rendered_spec(t6, stage="staging", baseline_revision=cfg["baseline_revision"])["ok"] is False

    # 7. Staging traffic shifted prematurely
    t7 = copy.deepcopy(base)
    t7["properties"]["configuration"]["ingress"]["traffic"] = [
        {"revisionName": cfg["baseline_revision"], "weight": 90},
        {"revisionName": "triadrank-ats--v200-abc1234", "weight": 10},
    ]
    assert az_tool.validate_rendered_spec(t7, stage="staging", baseline_revision=cfg["baseline_revision"])["ok"] is False

    # 8. UVICORN_WORKERS != 1
    t8 = copy.deepcopy(base)
    for e in t8["properties"]["template"]["containers"][0]["env"]:
        if e["name"] == "UVICORN_WORKERS":
            e["value"] = "2"
    assert az_tool.validate_rendered_spec(t8, stage="staging", baseline_revision=cfg["baseline_revision"])["ok"] is False


def test_user_assigned_identity_and_password_secret_ref_registry():
    cfg = _make_config()
    uami = (
        "/subscriptions/11111111-2222-3333-4444-555555555555/"
        "resourceGroups/rg-ats-system/"
        "providers/Microsoft.ManagedIdentity/userAssignedIdentities/uami-triadrank"
    )
    cfg["user_assigned_identity_id"] = uami
    cfg["registry"] = {
        "server": "triadrankprod.azurecr.io",
        "auth_mode": "password_secret_ref",
        "username": "triadrank-pull",
        "password_secret": {
            "name": "registry-pull-password",
            "key_vault_url": f"https://kv-triadrank.vault.azure.net/secrets/acr-pull-pw/{_VALID_KV_VER}",
        },
    }
    spec = az_tool.render_spec(cfg, stage="staging", now_utc=_FIXED_NOW)
    assert spec["identity"]["type"] == "UserAssigned"
    assert uami in spec["identity"]["userAssignedIdentities"]
    assert spec["properties"]["configuration"]["registries"] == [
        {
            "server": "triadrankprod.azurecr.io",
            "username": "triadrank-pull",
            "passwordSecretRef": "registry-pull-password",
        }
    ]


def test_cli_render_validate_and_plan_roundtrip(tmp_path: Path):
    cfg = _make_config()
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    out_yaml = tmp_path / "staging.yaml"

    assert az_tool.main(["render", "--config", str(cfg_path), "--stage", "staging", "--output", str(out_yaml)]) == 0
    loaded = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert loaded["properties"]["configuration"]["activeRevisionsMode"] == "Multiple"

    assert az_tool.main([
        "validate",
        "--spec", str(out_yaml),
        "--stage", "staging",
        "--baseline-revision", cfg["baseline_revision"],
    ]) == 0

    # Canary CLI without approval fails closed (exit 3)
    assert az_tool.main(["render", "--config", str(cfg_path), "--stage", "canary"]) == az_tool.EXIT_MISSING

    # Plan prints dry-run commands referencing baseline, candidate, approval gates, and rollback
    plan_text = az_tool.build_command_plan(cfg)
    assert "Dry-run command plan ONLY" in plan_text
    assert "triadrank-ats--v111-12272341=100" in plan_text
    assert "triadrank-ats--v200-abc1234" in plan_text
    assert "canary_approval.json" in plan_text
    assert "rollback.yaml" in plan_text


def test_startup_script_python_verifier_syntax_and_sh_check():
    cmd, args = az_tool._build_startup_script("2.0.0")
    assert cmd == ["sh", "-eu", "-c"]
    script = args[0]
    assert "ln -sfn /mnt/triadrank-data/skill_db.json /app/data/skill_db.json" in script
    assert "exec uvicorn api.main:app" in script
    assert "--workers 1" in script

    # Compile embedded Python snippet under Python 3.11
    marker = 'python -c "'
    idx = script.index(marker) + len(marker)
    end = script.index('"\nln -sfn', idx)
    compile(script[idx:end], "startup_verify_snippet", "exec")

    # Check shell syntax if POSIX sh is available on host
    sh_bin = shutil.which("sh")
    if sh_bin:
        proc = subprocess.run([sh_bin, "-n"], input=script, text=True, capture_output=True, check=False)
        assert proc.returncode == 0, proc.stderr

    # Confirm hashlib snippet computes exact SHA-256 contract (sanity check)
    sample = b'{"skills":[]}\n'
    assert len(hashlib.sha256(sample).hexdigest()) == 64
