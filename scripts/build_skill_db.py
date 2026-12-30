"""Build or verify the private skill database JSON for Tier-3 SkillTrie extraction.

Replaces the legacy undeclared ``skillNer`` runtime import with an explicit,
digest-verified private input workflow. The full ~31K skill dictionary is
private/gitignored and MUST NOT be published in git or public container images.

Provisioning modes:
  1. Explicit digest-verified private input (recommended):
       python scripts/build_skill_db.py \
         --input-json /secure/path/skillner_export.json \
         --expected-sha256 <64-hex-sha256> \
         --out data/skill_db.json

  2. Verify an already-provisioned private data/skill_db.json:
       python scripts/build_skill_db.py \
         --verify-only \
         --out data/skill_db.json \
         --expected-sha256 <64-hex-sha256>

  3. Explicit opt-in legacy mode when skillNer is installed locally:
       python scripts/build_skill_db.py --from-installed-skillner

  4. Minimal curated-only fixture (non-production smoke/dev ONLY; refuses to
     overwrite default data/skill_db.json unless explicitly allowed):
       python scripts/build_skill_db.py --curated-only --out /tmp/curated_skills.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "skill_db.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _is_sha256_hex(value: Optional[str]) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value.lower())


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute raw SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_sha256_lf_normalized(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute LF-normalized SHA-256 hex digest for portable JSON verification."""
    digest = hashlib.sha256()
    pending_cr = False
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            if pending_cr:
                chunk = b"\r" + chunk
                pending_cr = False
            if chunk.endswith(b"\r"):
                pending_cr = True
                chunk = chunk[:-1]
            digest.update(chunk.replace(b"\r\n", b"\n"))
    if pending_cr:
        digest.update(b"\r")
    return digest.hexdigest()


def verify_file_digest(path: Path, expected_sha256: str, mode: str = "raw") -> str:
    """Verify a file matches expected lowercase/uppercase 64-char SHA-256."""
    if not _is_sha256_hex(expected_sha256):
        raise ValueError(
            f"Invalid --expected-sha256 (must be 64-char hex digest, got length {len(expected_sha256 or '')})."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    if mode == "lf_normalized":
        actual = compute_sha256_lf_normalized(path)
    elif mode == "raw":
        actual = compute_sha256(path)
    else:
        raise ValueError(f"Unsupported sha256 mode: {mode!r} (expected 'raw' or 'lf_normalized').")
    if actual != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {path.name} (mode={mode}): "
            f"expected {expected_sha256.lower()}, actual {actual}."
        )
    return actual


def _normalize_skillner_mapping(raw_db: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Convert SkillNer SKILL_DB mapping ({id: {skill_name, skill_type, ...}}) to skill list."""
    skills: List[Dict[str, Any]] = []
    seen_names = set()

    for _skill_id, entry in raw_db.items():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("skill_name", "")).strip()
        if not name or name.lower() in seen_names:
            continue
        seen_names.add(name.lower())

        skill_type = entry.get("skill_type", "Hard Skill")
        if skill_type == "Soft Skill":
            category = "soft_skill"
        elif "cert" in name.lower() or skill_type == "Certification":
            category = "certification"
        else:
            category = "hard_skill"

        aliases = [name.lower()]
        hsf = str(entry.get("high_surface_form", "") or "").strip()
        if hsf and hsf.lower() not in aliases:
            aliases.append(hsf.lower())

        skills.append({
            "name": name,
            "category": category,
            "aliases": aliases,
        })

    return skills


def _load_private_input_skills(input_path: Path, expected_sha256: str, sha256_mode: str = "raw") -> tuple[List[Dict[str, Any]], str]:
    """Load and validate an explicit digest-verified private skill JSON input."""
    verified_digest = verify_file_digest(input_path, expected_sha256, mode=sha256_mode)
    raw = json.loads(input_path.read_text(encoding="utf-8"))

    if isinstance(raw, dict) and isinstance(raw.get("skills"), list):
        parsed: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw["skills"]):
            if not isinstance(item, dict) or not str(item.get("name") or "").strip():
                raise ValueError(f"Malformed skill entry at index {idx} in {input_path.name}.")
            name = str(item["name"]).strip()
            category = str(item.get("category") or "hard_skill").strip() or "hard_skill"
            raw_aliases = item.get("aliases")
            if raw_aliases is None:
                aliases = [name.lower()]
            elif isinstance(raw_aliases, list) and all(isinstance(a, str) for a in raw_aliases):
                aliases = [a.lower().strip() for a in raw_aliases if a.strip()] or [name.lower()]
            else:
                raise ValueError(f"Malformed aliases for skill {name!r} in {input_path.name}.")
            parsed.append({"name": name, "category": category, "aliases": aliases})
        return parsed, verified_digest

    if isinstance(raw, dict):
        parsed = _normalize_skillner_mapping(raw)
        if not parsed:
            raise ValueError(
                f"Private input {input_path.name} contained no valid SkillNer or {{'skills': [...]}} entries."
            )
        return parsed, verified_digest

    raise ValueError(
        f"Unsupported private input schema in {input_path.name}: expected JSON object "
        "({'skills': [...]} or SkillNer SKILL_DB mapping)."
    )


def extract_skillner_db() -> List[Dict[str, Any]]:
    """Extract all skills from an explicitly installed optional SkillNer package."""
    try:
        from skillNer.general_params import SKILL_DB
    except ImportError as exc:
        raise RuntimeError(
            "Optional package 'skillNer' is not installed and is not declared in runtime "
            "requirements. Provision a private digest-verified input with --input-json "
            "and --expected-sha256 (see docs/phase5/deployment.md)."
        ) from exc

    return _normalize_skillner_mapping(SKILL_DB)


def add_curated_skills() -> List[Dict[str, Any]]:
    """Hand-curated technical skills and abbreviations supplementing private SkillNer DB."""
    return [
        # Programming Languages (with abbreviations)
        {"name": "Python", "category": "programming_language", "aliases": ["python", "python3", "py", "python programming"]},
        {"name": "JavaScript", "category": "programming_language", "aliases": ["javascript", "js", "ecmascript", "es6", "es2015"]},
        {"name": "TypeScript", "category": "programming_language", "aliases": ["typescript", "ts"]},
        {"name": "C++", "category": "programming_language", "aliases": ["c++", "cpp", "c plus plus", "cxx"]},
        {"name": "C#", "category": "programming_language", "aliases": ["c#", "c sharp", "csharp"]},
        {"name": "Go", "category": "programming_language", "aliases": ["golang", "go language"]},
        {"name": "Rust", "category": "programming_language", "aliases": ["rust", "rustlang"]},
        {"name": "Scala", "category": "programming_language", "aliases": ["scala"]},
        {"name": "Kotlin", "category": "programming_language", "aliases": ["kotlin"]},
        {"name": "Swift", "category": "programming_language", "aliases": ["swift"]},
        {"name": "Dart", "category": "programming_language", "aliases": ["dart", "flutter"]},

        # ML / Data Science
        {"name": "Machine Learning", "category": "ml_ds", "aliases": ["machine learning", "ml"]},
        {"name": "Deep Learning", "category": "ml_ds", "aliases": ["deep learning", "dl"]},
        {"name": "Natural Language Processing", "category": "ml_ds", "aliases": ["natural language processing", "nlp"]},
        {"name": "Computer Vision", "category": "ml_ds", "aliases": ["computer vision", "machine vision"]},
        {"name": "Data Science", "category": "ml_ds", "aliases": ["data science"]},
        {"name": "Data Engineering", "category": "ml_ds", "aliases": ["data engineering"]},
        {"name": "Data Analytics", "category": "ml_ds", "aliases": ["data analytics", "data analysis", "analytics"]},
        {"name": "Business Intelligence", "category": "ml_ds", "aliases": ["business intelligence", "bi"]},
        {"name": "Artificial Intelligence", "category": "ml_ds", "aliases": ["artificial intelligence", "ai"]},
        {"name": "Generative AI", "category": "ml_ds", "aliases": ["generative ai", "gen ai", "genai"]},
        {"name": "Large Language Models", "category": "ml_ds", "aliases": ["large language models", "llm", "llms"]},
        {"name": "RAG", "category": "ml_ds", "aliases": ["retrieval augmented generation", "rag"]},
        {"name": "Recommender Systems", "category": "ml_ds", "aliases": ["recommender systems", "recommender system", "recsys"]},
        {"name": "Time Series", "category": "ml_ds", "aliases": ["time series", "time series analysis", "time series forecasting"]},

        # Cloud / DevOps
        {"name": "Kubernetes", "category": "devops", "aliases": ["kubernetes", "k8s", "kube"]},
        {"name": "Docker", "category": "devops", "aliases": ["docker"]},
        {"name": "Terraform", "category": "devops", "aliases": ["terraform"]},
        {"name": "Ansible", "category": "devops", "aliases": ["ansible"]},
        {"name": "GitHub Actions", "category": "devops", "aliases": ["github actions", "gh actions", "github action"]},
        {"name": "GitLab CI", "category": "devops", "aliases": ["gitlab ci", "gitlab-ci"]},
        {"name": "Prometheus", "category": "devops", "aliases": ["prometheus"]},
        {"name": "Grafana", "category": "devops", "aliases": ["grafana"]},
        {"name": "Helm", "category": "devops", "aliases": ["helm", "helm charts", "helm chart"]},
        {"name": "Istio", "category": "devops", "aliases": ["istio", "istio service mesh"]},
        {"name": "Service Mesh", "category": "devops", "aliases": ["service mesh"]},
        {"name": "Microservices", "category": "devops", "aliases": ["microservices", "micro service", "micro service architecture"]},
        {"name": "Serverless", "category": "devops", "aliases": ["serverless", "server less"]},
        {"name": "SRE", "category": "devops", "aliases": ["site reliability engineering", "sre"]},
        {"name": "MLOps", "category": "devops", "aliases": ["mlops", "ml ops"]},
        {"name": "DevOps", "category": "devops", "aliases": ["devops"]},
        {"name": "CI/CD", "category": "devops", "aliases": ["ci/cd", "ci cd", "continuous integration", "continuous deployment", "continuous delivery"]},

        # Web / Full-Stack
        {"name": "Node.js", "category": "framework", "aliases": ["node.js", "nodejs", "node", "node js"]},
        {"name": "React", "category": "framework", "aliases": ["react", "react.js", "reactjs", "react js"]},
        {"name": "Angular", "category": "framework", "aliases": ["angular", "angular.js", "angularjs", "angular 2+"]},
        {"name": "Vue.js", "category": "framework", "aliases": ["vue", "vue.js", "vuejs"]},
        {"name": "Next.js", "category": "framework", "aliases": ["next.js", "nextjs"]},
        {"name": "Nuxt.js", "category": "framework", "aliases": ["nuxt", "nuxt.js", "nuxtjs"]},
        {"name": "Svelte", "category": "framework", "aliases": ["svelte", "sveltekit"]},
        {"name": "Spring Boot", "category": "framework", "aliases": ["spring boot", "springboot"]},
        {"name": "Spring Framework", "category": "framework", "aliases": ["spring framework"]},
        {"name": ".NET", "category": "framework", "aliases": [".net", "dotnet", "dot net"]},
        {"name": "ASP.NET", "category": "framework", "aliases": ["asp.net", "aspnet", "asp dot net"]},
        {"name": "GraphQL", "category": "tool", "aliases": ["graphql", "gql"]},
        {"name": "REST API", "category": "tool", "aliases": ["rest api", "restful api", "restful", "rest apis"]},
        {"name": "gRPC", "category": "tool", "aliases": ["grpc", "g rpc"]},

        # Databases
        {"name": "SQL", "category": "database", "aliases": ["sql"]},
        {"name": "NoSQL", "category": "database", "aliases": ["nosql", "no sql"]},
        {"name": "PostgreSQL", "category": "database", "aliases": ["postgresql", "postgres", "psql"]},
        {"name": "MongoDB", "category": "database", "aliases": ["mongodb", "mongo"]},
        {"name": "Redis", "category": "database", "aliases": ["redis"]},
        {"name": "Elasticsearch", "category": "database", "aliases": ["elasticsearch", "elastic search"]},
        {"name": "BigQuery", "category": "database", "aliases": ["bigquery", "big query"]},
        {"name": "Snowflake", "category": "database", "aliases": ["snowflake"]},
        {"name": "Redshift", "category": "database", "aliases": ["redshift", "amazon redshift"]},
        {"name": "Databricks", "category": "database", "aliases": ["databricks"]},

        # Tools
        {"name": "Git", "category": "tool", "aliases": ["git", "git vcs"]},
        {"name": "Jupyter", "category": "tool", "aliases": ["jupyter", "jupyter notebook", "jupyter lab"]},
        {"name": "VS Code", "category": "tool", "aliases": ["vs code", "vscode", "visual studio code"]},

        # Soft Skills
        {"name": "Problem Solving", "category": "soft_skill", "aliases": ["problem solving", "problem-solving"]},
        {"name": "Critical Thinking", "category": "soft_skill", "aliases": ["critical thinking", "critical-thinking"]},
        {"name": "Agile", "category": "soft_skill", "aliases": ["agile", "agile methodology"]},
        {"name": "Scrum", "category": "soft_skill", "aliases": ["scrum", "scrum master"]},
        {"name": "Kanban", "category": "soft_skill", "aliases": ["kanban"]},
        {"name": "Cross-functional Collaboration", "category": "soft_skill", "aliases": ["cross functional", "cross-functional", "cross team"]},
        {"name": "Stakeholder Management", "category": "soft_skill", "aliases": ["stakeholder management", "stakeholder"]},
        {"name": "Mentoring", "category": "soft_skill", "aliases": ["mentoring", "mentorship"]},
        {"name": "Presentation", "category": "soft_skill", "aliases": ["presentation", "presentation skills"]},
    ]


def deduplicate(skills: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate aliases across skill entries (first occurrence wins)."""
    seen_aliases = set()
    deduped: List[Dict[str, Any]] = []
    for skill in skills:
        unique_aliases = []
        for alias in skill["aliases"]:
            if alias not in seen_aliases:
                seen_aliases.add(alias)
                unique_aliases.append(alias)
        if unique_aliases:
            deduped.append({**skill, "aliases": unique_aliases})
    return deduped


def write_skill_db(
    output_path: Path,
    skills: List[Dict[str, Any]],
    *,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically write LF-normalized skill DB JSON and return integrity metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"skills": skills}
    if provenance is not None:
        payload["provenance"] = provenance
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    tmp_path.replace(output_path)

    digest = compute_sha256(output_path)
    alias_count = sum(len(s["aliases"]) for s in skills)
    return {
        "output": str(output_path),
        "skill_count": len(skills),
        "alias_count": alias_count,
        "sha256": digest,
        "size_bytes": int(output_path.stat().st_size),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or verify TriadRank ATS skill_db.json from explicit private input."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--input-json",
        type=Path,
        help="Path to private SkillNer or {'skills': [...]} JSON export (requires --expected-sha256).",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify SHA-256 of an existing skill_db.json (requires --expected-sha256).",
    )
    mode.add_argument(
        "--from-installed-skillner",
        action="store_true",
        help="Legacy opt-in: extract from locally installed optional 'skillNer' package.",
    )
    mode.add_argument(
        "--curated-only",
        action="store_true",
        help="Build minimal curated-only JSON for non-production smoke/dev tests only.",
    )

    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Expected 64-char hex SHA-256 digest of --input-json (or --out with --verify-only).",
    )
    parser.add_argument(
        "--sha256-mode",
        choices=("raw", "lf_normalized"),
        default="raw",
        help="Digest mode for --expected-sha256 verification (default: raw).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--allow-minimal-output",
        action="store_true",
        help="Allow --curated-only to write to the default data/skill_db.json path.",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        if not args.expected_sha256:
            print("ERROR: --verify-only requires --expected-sha256.", file=sys.stderr)
            return 2
        try:
            digest = verify_file_digest(args.out, args.expected_sha256, mode=args.sha256_mode)
        except FileNotFoundError as exc:
            print(f"ERROR (missing): {exc}", file=sys.stderr)
            return 3
        except ValueError as exc:
            print(f"ERROR (integrity): {exc}", file=sys.stderr)
            return 4
        print(json.dumps({
            "ok": True,
            "mode": "verify_only",
            "path": str(args.out),
            "sha256": digest,
            "sha256_mode": args.sha256_mode,
        }, indent=2))
        return 0

    if args.input_json is not None:
        if not args.expected_sha256:
            print(
                "ERROR: --input-json requires --expected-sha256 for digest-verified provisioning.",
                file=sys.stderr,
            )
            return 2
        try:
            private_skills, input_digest = _load_private_input_skills(
                args.input_json,
                args.expected_sha256,
                sha256_mode=args.sha256_mode,
            )
        except FileNotFoundError as exc:
            print(f"ERROR (missing): {exc}", file=sys.stderr)
            return 3
        except ValueError as exc:
            print(f"ERROR (integrity): {exc}", file=sys.stderr)
            return 4
        combined = deduplicate(private_skills + add_curated_skills())
        provenance = {
            "mode": "verified_private_input",
            "input_sha256": input_digest,
            "input_sha256_mode": args.sha256_mode,
            "private_skill_count": len(private_skills),
            "contains_private_data": True,
        }
    elif args.from_installed_skillner:
        try:
            skillner_skills = extract_skillner_db()
        except RuntimeError as exc:
            print(f"ERROR (missing dependency): {exc}", file=sys.stderr)
            return 3
        combined = deduplicate(skillner_skills + add_curated_skills())
        provenance = {
            "mode": "legacy_installed_skillner",
            "private_skill_count": len(skillner_skills),
            "contains_private_data": True,
        }
    else:
        # --curated-only
        if args.out.resolve() == DEFAULT_OUTPUT_PATH.resolve() and not args.allow_minimal_output:
            print(
                "ERROR: --curated-only produces a minimal non-production dictionary and refuses "
                "to overwrite data/skill_db.json. Specify a different --out path (or pass "
                "--allow-minimal-output intentionally for non-production testing).",
                file=sys.stderr,
            )
            return 2
        combined = deduplicate(add_curated_skills())
        provenance = {
            "mode": "curated_only_minimal",
            "contains_private_data": False,
        }

    meta = write_skill_db(args.out, combined, provenance=provenance)
    cats = Counter(s["category"] for s in combined)
    meta["categories"] = dict(cats.most_common())
    meta["provenance_mode"] = provenance["mode"]
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
