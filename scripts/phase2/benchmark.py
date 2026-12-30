"""Benchmark validation, blind human-labeling export, and judgment import."""

from __future__ import annotations

import copy
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

VALID_SOURCES = frozenset({"synthetic_authored", "human_adjudicated"})
VALID_DIFFICULTY_TAGS = frozenset({
    "strong_fit",
    "partial_fit",
    "weak_adjacent",
    "hard_negative_same_category",
    "hard_negative_keyword_stuffed",
    "hard_negative_cross_category",
})
REQUIRED_JUDGMENT_FIELDS = ("query_id", "item_id", "annotator_id", "grade", "source")


class BenchmarkValidationError(ValueError):
    """Raised when a benchmark or human-judgment import fails validation."""


def validate_benchmark(
    data: Dict[str, Any],
    allowed_categories: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Validate benchmark structure and enforce strict synthetic-vs-human provenance."""
    errors: List[str] = []
    if not isinstance(data, dict):
        raise BenchmarkValidationError("Benchmark root must be a JSON object")

    for key in ("schema_version", "benchmark_id", "source", "is_human_judgment", "provenance", "grade_scale", "queries"):
        if key not in data:
            errors.append(f"Missing required top-level key: {key}")

    if data.get("schema_version") != "1.0.0":
        errors.append(f"Unsupported schema_version: {data.get('schema_version')!r}")

    source = data.get("source")
    if source not in VALID_SOURCES:
        errors.append(f"Invalid source: {source!r}")

    is_human = data.get("is_human_judgment")
    if not isinstance(is_human, bool):
        errors.append("is_human_judgment must be a boolean")

    prov = data.get("provenance")
    if not isinstance(prov, dict):
        errors.append("provenance must be an object")
    else:
        for key in ("created_by", "human_adjudicated", "contains_private_data", "notes"):
            if key not in prov:
                errors.append(f"Missing provenance.{key}")
        if prov.get("contains_private_data") is not False:
            errors.append("provenance.contains_private_data must be false for Phase 2 benchmarks")
        if not isinstance(prov.get("human_adjudicated"), bool):
            errors.append("provenance.human_adjudicated must be a boolean")
        if source == "synthetic_authored":
            if is_human is not False:
                errors.append("synthetic_authored benchmark cannot set is_human_judgment=true")
            if prov.get("human_adjudicated") is not False:
                errors.append("synthetic_authored benchmark cannot set provenance.human_adjudicated=true")
        elif source == "human_adjudicated":
            if is_human is not True or prov.get("human_adjudicated") is not True:
                errors.append("human_adjudicated benchmark must set is_human_judgment=true and provenance.human_adjudicated=true")
            ann_count = prov.get("annotator_count")
            if ann_count is not None and (isinstance(ann_count, bool) or not isinstance(ann_count, int) or ann_count < 1):
                errors.append("human_adjudicated benchmark provenance.annotator_count must be an integer >= 1")

    grade_scale = data.get("grade_scale")
    if not isinstance(grade_scale, dict) or not all(str(g) in grade_scale for g in range(4)):
        errors.append("grade_scale must define string keys '0', '1', '2', '3'")

    queries = data.get("queries")
    if not isinstance(queries, list) or len(queries) == 0:
        errors.append("queries must be a non-empty list")
        queries = []

    seen_qids: Set[str] = set()
    total_candidates = 0
    grade_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    categories_seen: Set[str] = set()
    difficulty_counts: Dict[str, int] = defaultdict(int)

    for q_idx, q in enumerate(queries):
        prefix = f"queries[{q_idx}]"
        if not isinstance(q, dict):
            errors.append(f"{prefix} must be an object")
            continue
        qid = q.get("query_id")
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"{prefix}.query_id must be a non-empty string")
        elif qid in seen_qids:
            errors.append(f"Duplicate query_id: {qid}")
        else:
            seen_qids.add(qid)

        jc = q.get("job_category")
        if not isinstance(jc, str) or not jc.strip():
            errors.append(f"{prefix}.job_category must be a non-empty string")
        else:
            categories_seen.add(jc)
            if allowed_categories is not None and jc not in allowed_categories:
                errors.append(f"{prefix}.job_category {jc!r} not in allowed categories")

        jd = q.get("job_description")
        if not isinstance(jd, str) or len(jd.strip()) < 30:
            errors.append(f"{prefix}.job_description must be at least 30 characters")

        cands = q.get("candidates")
        if not isinstance(cands, list) or len(cands) < 2:
            errors.append(f"{prefix}.candidates must be a list of at least 2 items")
            continue

        seen_cids: Set[str] = set()
        query_grades: Set[int] = set()
        for c_idx, c in enumerate(cands):
            cp = f"{prefix}.candidates[{c_idx}]"
            if not isinstance(c, dict):
                errors.append(f"{cp} must be an object")
                continue
            cid = c.get("candidate_id")
            if not isinstance(cid, str) or not cid.strip():
                errors.append(f"{cp}.candidate_id must be a non-empty string")
            elif cid in seen_cids:
                errors.append(f"Duplicate candidate_id {cid!r} in query {qid!r}")
            else:
                seen_cids.add(cid)

            text = c.get("resume_text")
            if not isinstance(text, str) or len(text.strip()) < 40:
                errors.append(f"{cp}.resume_text must be at least 40 characters")

            grade = c.get("relevance_grade")
            if isinstance(grade, bool) or not isinstance(grade, int) or grade not in (0, 1, 2, 3):
                errors.append(f"{cp}.relevance_grade must be an integer in 0..3, got {grade!r}")
            else:
                grade_counts[grade] += 1
                query_grades.add(grade)

            rsrc = c.get("relevance_source")
            c_human = c.get("is_human_judgment")
            if rsrc not in VALID_SOURCES:
                errors.append(f"{cp}.relevance_source invalid: {rsrc!r}")
            if not isinstance(c_human, bool):
                errors.append(f"{cp}.is_human_judgment must be boolean")
            if rsrc == "synthetic_authored" and c_human is True:
                errors.append(f"{cp}: synthetic_authored candidate cannot set is_human_judgment=true")
            if rsrc == "human_adjudicated" and c_human is not True:
                errors.append(f"{cp}: human_adjudicated candidate must set is_human_judgment=true")
            if source == "synthetic_authored" and (rsrc != "synthetic_authored" or c_human is True):
                errors.append(f"{cp}: synthetic benchmark cannot contain human-tagged candidate labels")
            if source == "human_adjudicated" and (rsrc != "human_adjudicated" or c_human is not True):
                errors.append(f"{cp}: human_adjudicated benchmark cannot contain synthetic or non-human candidate labels")

            dtag = c.get("difficulty_tag")
            if dtag not in VALID_DIFFICULTY_TAGS:
                errors.append(f"{cp}.difficulty_tag invalid: {dtag!r}")
            else:
                difficulty_counts[dtag] += 1

            tcat = c.get("true_category")
            if not isinstance(tcat, str) or not tcat.strip():
                errors.append(f"{cp}.true_category must be a non-empty string")
            elif allowed_categories is not None and tcat not in allowed_categories:
                errors.append(f"{cp}.true_category {tcat!r} not in allowed categories")

            total_candidates += 1

        if len(query_grades) < 2:
            errors.append(f"{prefix} ({qid}): must contain at least 2 distinct relevance grades")

    if errors:
        raise BenchmarkValidationError("; ".join(errors))

    return {
        "valid": True,
        "benchmark_id": data["benchmark_id"],
        "source": source,
        "is_human_judgment": is_human,
        "num_queries": len(queries),
        "num_categories": len(categories_seen),
        "categories": sorted(categories_seen),
        "total_candidates": total_candidates,
        "grade_counts": {str(k): v for k, v in sorted(grade_counts.items())},
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
    }


def load_benchmark(
    path: str | Path,
    allowed_categories: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Benchmark file not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BenchmarkValidationError(f"Malformed JSON in {p}: {exc}") from exc
    validate_benchmark(data, allowed_categories=allowed_categories)
    return data


def export_blind_labeling_sheet(
    benchmark: Dict[str, Any],
    out_sheet_path: str | Path,
    out_key_path: str | Path,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Export randomized, anonymized blind labeling CSV + separate mapping key."""
    validate_benchmark(benchmark)
    rng = random.Random(seed)
    rows: List[Dict[str, str]] = []
    key_entries: Dict[str, Dict[str, str]] = {}
    counter = 1

    for q in benchmark["queries"]:
        cands = list(q["candidates"])
        rng.shuffle(cands)
        for c in cands:
            item_id = f"item_{counter:04d}"
            counter += 1
            rows.append({
                "query_id": q["query_id"],
                "job_category": q["job_category"],
                "job_description": q["job_description"],
                "item_id": item_id,
                "resume_text": c["resume_text"],
            })
            key_entries[f"{q['query_id']}::{item_id}"] = {
                "query_id": q["query_id"],
                "item_id": item_id,
                "candidate_id": c["candidate_id"],
                "true_category": c["true_category"],
                "difficulty_tag": c["difficulty_tag"],
                "original_source": c["relevance_source"],
            }

    sheet_p = Path(out_sheet_path)
    sheet_p.parent.mkdir(parents=True, exist_ok=True)
    with sheet_p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["query_id", "job_category", "job_description", "item_id", "resume_text"],
        )
        writer.writeheader()
        writer.writerows(rows)

    key_p = Path(out_key_path)
    key_p.parent.mkdir(parents=True, exist_ok=True)
    key_payload = {
        "benchmark_id": benchmark["benchmark_id"],
        "seed": seed,
        "item_count": len(rows),
        "note": "Keep separate from annotators during blind labeling.",
        "entries": key_entries,
    }
    key_p.write_text(json.dumps(key_payload, indent=2), encoding="utf-8")
    return {
        "sheet_path": str(sheet_p),
        "key_path": str(key_p),
        "item_count": len(rows),
        "seed": seed,
    }


def _cohens_kappa(a: Sequence[int], b: Sequence[int], weighted: bool = False) -> Optional[float]:
    if len(a) != len(b) or len(a) == 0:
        return None
    n = len(a)
    levels = 4  # grades 0..3
    observed = np.zeros((levels, levels), dtype=float)
    for x, y in zip(a, b):
        observed[x, y] += 1.0
    hist_a = observed.sum(axis=1)
    hist_b = observed.sum(axis=0)
    expected = np.outer(hist_a, hist_b) / n

    if weighted:
        w = np.zeros((levels, levels), dtype=float)
        for i in range(levels):
            for j in range(levels):
                w[i, j] = ((i - j) ** 2) / ((levels - 1) ** 2)
        num = float(np.sum(w * observed))
        den = float(np.sum(w * expected))
        return None if den == 0.0 else float(1.0 - num / den)
    else:
        p_o = float(np.trace(observed) / n)
        p_e = float(np.trace(expected) / n)
        if abs(1.0 - p_e) < 1e-12:
            return None
        return float((p_o - p_e) / (1.0 - p_e))


def compute_inter_annotator_agreement(
    judgments: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute pairwise exact agreement, Cohen's kappa, and quadratic weighted kappa."""
    by_item: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(dict)
    annotators: Set[str] = set()
    for row in judgments:
        by_item[(row["query_id"], row["item_id"])][row["annotator_id"]] = row["grade"]
        annotators.add(row["annotator_id"])

    sorted_ann = sorted(annotators)
    pairs: List[Dict[str, Any]] = []
    disagreements_ge_2 = 0
    overlapping_items = 0

    for item_key, ratings in by_item.items():
        if len(ratings) >= 2:
            overlapping_items += 1
            vals = list(ratings.values())
            if max(vals) - min(vals) >= 2:
                disagreements_ge_2 += 1

    for i in range(len(sorted_ann)):
        for j in range(i + 1, len(sorted_ann)):
            a1, a2 = sorted_ann[i], sorted_ann[j]
            vals_a, vals_b = [], []
            for ratings in by_item.values():
                if a1 in ratings and a2 in ratings:
                    vals_a.append(ratings[a1])
                    vals_b.append(ratings[a2])
            if not vals_a:
                continue
            exact = sum(1 for x, y in zip(vals_a, vals_b) if x == y) / len(vals_a)
            kappa = _cohens_kappa(vals_a, vals_b, weighted=False)
            qwk = _cohens_kappa(vals_a, vals_b, weighted=True)
            pairs.append({
                "annotator_a": a1,
                "annotator_b": a2,
                "shared_items": len(vals_a),
                "exact_agreement": round(exact, 6),
                "cohens_kappa": round(kappa, 6) if kappa is not None else None,
                "quadratic_weighted_kappa": round(qwk, 6) if qwk is not None else None,
            })

    return {
        "annotator_count": len(sorted_ann),
        "overlapping_items": overlapping_items,
        "adjudication_needed_diff_ge_2": disagreements_ge_2,
        "pairwise": pairs,
    }


def _read_judgment_rows(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            missing = [col for col in REQUIRED_JUDGMENT_FIELDS if col not in fieldnames]
            if missing:
                raise BenchmarkValidationError(f"CSV missing required columns: {missing}")
            return list(reader)
    if suffix == ".jsonl":
        rows: List[Dict[str, Any]] = []
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise BenchmarkValidationError(f"Malformed JSONL at line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise BenchmarkValidationError(f"JSONL line {line_no} must be a JSON object")
            rows.append(obj)
        return rows
    raise BenchmarkValidationError(f"Unsupported human judgments format: {path.suffix} (use .csv or .jsonl)")


def import_human_judgments(
    judgments_path: str | Path,
    key_path: str | Path,
) -> Dict[str, Any]:
    """Validate and join blind human judgments against a blind key.

    Strictly rejects missing fields, synthetic-tagged entries, out-of-range
    grades, duplicate (query_id, item_id, annotator_id) tuples, and unknown items.
    """
    jp = Path(judgments_path)
    kp = Path(key_path)
    if not jp.exists():
        raise FileNotFoundError(f"Judgments file not found: {jp}")
    if not kp.exists():
        raise FileNotFoundError(f"Blind key file not found: {kp}")

    try:
        key_data = json.loads(kp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BenchmarkValidationError(f"Malformed key JSON in {kp}: {exc}") from exc
    entries = key_data.get("entries")
    if not isinstance(entries, dict):
        raise BenchmarkValidationError("Blind key JSON must contain an 'entries' object")

    raw_rows = _read_judgment_rows(jp)
    if not raw_rows:
        raise BenchmarkValidationError("Judgments file contains zero data rows")

    validated: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str, str]] = set()
    errors: List[str] = []

    for idx, row in enumerate(raw_rows, start=1):
        missing = [k for k in REQUIRED_JUDGMENT_FIELDS if k not in row or str(row[k]).strip() == ""]
        if missing:
            errors.append(f"Row {idx}: missing or empty fields {missing}")
            continue

        qid = str(row["query_id"]).strip()
        item_id = str(row["item_id"]).strip()
        ann_id = str(row["annotator_id"]).strip()
        src = str(row["source"]).strip()

        if src != "human_adjudicated":
            errors.append(
                f"Row {idx}: invalid source {src!r}; human import requires 'human_adjudicated'"
            )
            continue

        raw_grade = row["grade"]
        if isinstance(raw_grade, bool):
            errors.append(f"Row {idx}: grade must be integer 0..3, got boolean")
            continue
        try:
            grade_str = str(raw_grade).strip()
            if grade_str not in ("0", "1", "2", "3"):
                raise ValueError(grade_str)
            grade = int(grade_str)
        except ValueError:
            errors.append(f"Row {idx}: grade must be integer 0..3, got {raw_grade!r}")
            continue

        lookup = f"{qid}::{item_id}"
        if lookup not in entries:
            errors.append(f"Row {idx}: unknown (query_id, item_id) pair {lookup!r}")
            continue

        dedup_key = (qid, item_id, ann_id)
        if dedup_key in seen_keys:
            errors.append(f"Row {idx}: duplicate judgment for {dedup_key}")
            continue
        seen_keys.add(dedup_key)

        mapped = entries[lookup]
        validated.append({
            "query_id": qid,
            "item_id": item_id,
            "candidate_id": mapped["candidate_id"],
            "annotator_id": ann_id,
            "grade": grade,
            "source": "human_adjudicated",
            "is_human_judgment": True,
            "rationale": str(row.get("rationale") or "").strip(),
            "adjudicated_at": str(row.get("adjudicated_at") or "").strip(),
        })

    if errors:
        raise BenchmarkValidationError("; ".join(errors))

    covered_items = {(r["query_id"], r["item_id"]) for r in validated}
    agreement = compute_inter_annotator_agreement(validated)
    return {
        "benchmark_id": key_data.get("benchmark_id"),
        "source": "human_adjudicated",
        "is_human_judgment": True,
        "accepted_rows": len(validated),
        "unique_items_labeled": len(covered_items),
        "expected_items": len(entries),
        "coverage_ratio": round(len(covered_items) / len(entries), 6) if entries else 0.0,
        "agreement": agreement,
        "judgments": validated,
    }


def build_human_benchmark(
    base_benchmark: Dict[str, Any],
    imported: Dict[str, Any],
    key_entries: Optional[Dict[str, Dict[str, str]]] = None,
    benchmark_id: Optional[str] = None,
    created_by: str = "human_adjudicators",
    notes: Optional[str] = None,
    allowed_categories: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Convert a COMPLETE, unambiguous validated adjudication set into a benchmark.

    Rejects:
      - missing candidates (incomplete coverage)
      - mismatched benchmark_id, key entries, or unknown (query_id, candidate_id) pairs
      - conflicting grades across annotators on the same candidate
      - synthetic-tagged or non-human judgment rows
    """
    validate_benchmark(base_benchmark, allowed_categories=allowed_categories)

    if not isinstance(imported, dict):
        raise BenchmarkValidationError("Imported judgments payload must be an object")
    if imported.get("source") != "human_adjudicated" or imported.get("is_human_judgment") is not True:
        raise BenchmarkValidationError("Human benchmark conversion requires source='human_adjudicated' and is_human_judgment=true")

    base_id = base_benchmark["benchmark_id"]
    imp_id = imported.get("benchmark_id")
    if imp_id != base_id:
        raise BenchmarkValidationError(
            f"Benchmark ID mismatch between base ({base_id!r}) and judgments ({imp_id!r})"
        )

    expected_pairs: Set[Tuple[str, str]] = {
        (q["query_id"], c["candidate_id"])
        for q in base_benchmark["queries"]
        for c in q["candidates"]
    }

    if key_entries is not None:
        if not isinstance(key_entries, dict):
            raise BenchmarkValidationError("key_entries must be a dict")
        key_pairs: Set[Tuple[str, str]] = set()
        for k, entry in key_entries.items():
            if not isinstance(entry, dict) or "query_id" not in entry or "candidate_id" not in entry:
                raise BenchmarkValidationError(f"Malformed blind key entry {k!r}")
            pair = (str(entry["query_id"]), str(entry["candidate_id"]))
            if pair in key_pairs:
                raise BenchmarkValidationError(f"Duplicate candidate mapping in blind key: {pair}")
            key_pairs.add(pair)
        if key_pairs != expected_pairs:
            missing_key = sorted(expected_pairs - key_pairs)
            extra_key = sorted(key_pairs - expected_pairs)
            parts = []
            if missing_key:
                parts.append(f"missing from key={missing_key[:5]}")
            if extra_key:
                parts.append(f"unknown in key={extra_key[:5]}")
            raise BenchmarkValidationError(f"Blind key mismatch with base benchmark: {'; '.join(parts)}")

    judgments = imported.get("judgments")
    if not isinstance(judgments, list) or not judgments:
        raise BenchmarkValidationError("Imported judgments list must be non-empty")

    grades_by_pair: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
    rationales_by_pair: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    annotators: Set[str] = set()
    errors: List[str] = []

    for idx, row in enumerate(judgments, start=1):
        if not isinstance(row, dict):
            errors.append(f"Judgment {idx}: must be an object")
            continue
        if row.get("source") != "human_adjudicated" or row.get("is_human_judgment") is not True:
            errors.append(f"Judgment {idx}: requires source='human_adjudicated' and is_human_judgment=true")
            continue
        qid = str(row.get("query_id", "")).strip()
        cid = str(row.get("candidate_id", "")).strip()
        ann = str(row.get("annotator_id", "")).strip()
        grade = row.get("grade")
        if not qid or not cid or not ann:
            errors.append(f"Judgment {idx}: missing query_id, candidate_id, or annotator_id")
            continue
        if isinstance(grade, bool) or not isinstance(grade, int) or grade not in (0, 1, 2, 3):
            errors.append(f"Judgment {idx}: grade must be integer 0..3, got {grade!r}")
            continue
        pair = (qid, cid)
        if pair not in expected_pairs:
            errors.append(f"Judgment {idx}: mismatched (query_id, candidate_id) {pair!r} not in base benchmark")
            continue
        grades_by_pair[pair].add(grade)
        annotators.add(ann)
        rat = str(row.get("rationale") or "").strip()
        if rat:
            rationales_by_pair[pair].append(f"{ann}: {rat}")

    if errors:
        raise BenchmarkValidationError("; ".join(errors))

    missing_pairs = sorted(expected_pairs - set(grades_by_pair.keys()))
    if missing_pairs:
        raise BenchmarkValidationError(
            f"Incomplete adjudication set: missing grades for {len(missing_pairs)} candidate(s), e.g. {missing_pairs[:5]}"
        )

    conflicts = {
        pair: sorted(gset)
        for pair, gset in sorted(grades_by_pair.items())
        if len(gset) > 1
    }
    if conflicts:
        sample = [f"{p}={gs}" for p, gs in list(conflicts.items())[:5]]
        raise BenchmarkValidationError(
            f"Ambiguous adjudication set: conflicting grades on {len(conflicts)} candidate(s): {', '.join(sample)}"
        )

    queries_out: List[Dict[str, Any]] = []
    for q in base_benchmark["queries"]:
        q_copy = copy.deepcopy(q)
        for c in q_copy["candidates"]:
            pair = (q_copy["query_id"], c["candidate_id"])
            c["relevance_grade"] = next(iter(grades_by_pair[pair]))
            c["relevance_source"] = "human_adjudicated"
            c["is_human_judgment"] = True
            if rationales_by_pair[pair]:
                c["rationale"] = " | ".join(rationales_by_pair[pair])
            else:
                c.pop("rationale", None)
        queries_out.append(q_copy)

    out_id = benchmark_id or f"{base_id}-human-adjudicated"
    out_notes = notes or (
        f"Converted from complete, unambiguous human adjudication of {len(expected_pairs)} items "
        f"across {len(annotators)} annotator(s) using candidate pool from {base_id!r}. "
        "No synthetic grades retained."
    )
    out_benchmark: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "benchmark_id": out_id,
        "description": f"Human-adjudicated graded-relevance benchmark derived from candidate pool {base_id}.",
        "source": "human_adjudicated",
        "is_human_judgment": True,
        "provenance": {
            "created_by": created_by,
            "human_adjudicated": True,
            "contains_private_data": False,
            "annotator_count": len(annotators),
            "derived_from_benchmark_id": base_id,
            "total_judgment_rows": len(judgments),
            "coverage_ratio": 1.0,
            "agreement": imported.get("agreement"),
            "notes": out_notes,
        },
        "grade_scale": copy.deepcopy(base_benchmark["grade_scale"]),
        "queries": queries_out,
    }
    validate_benchmark(out_benchmark, allowed_categories=allowed_categories)
    return out_benchmark


def convert_judgments_to_benchmark(
    base_benchmark_path: str | Path,
    judgments_path: str | Path,
    key_path: str | Path,
    out_path: str | Path,
    benchmark_id: Optional[str] = None,
    created_by: str = "human_adjudicators",
    notes: Optional[str] = None,
    allowed_categories: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Load base benchmark, blind key, and human judgments; write validated human benchmark."""
    base_bench = load_benchmark(base_benchmark_path, allowed_categories=allowed_categories)
    kp = Path(key_path)
    if not kp.exists():
        raise FileNotFoundError(f"Blind key file not found: {kp}")
    try:
        key_data = json.loads(kp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BenchmarkValidationError(f"Malformed key JSON in {kp}: {exc}") from exc
    if not isinstance(key_data, dict) or not isinstance(key_data.get("entries"), dict):
        raise BenchmarkValidationError("Blind key JSON must contain an 'entries' object")

    imported = import_human_judgments(judgments_path, key_path)
    human_bench = build_human_benchmark(
        base_benchmark=base_bench,
        imported=imported,
        key_entries=key_data["entries"],
        benchmark_id=benchmark_id,
        created_by=created_by,
        notes=notes,
        allowed_categories=allowed_categories,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(human_bench, indent=2), encoding="utf-8")
    return {
        "output_path": str(out),
        "validation": validate_benchmark(human_bench, allowed_categories=allowed_categories),
        "annotator_count": human_bench["provenance"]["annotator_count"],
        "total_judgment_rows": human_bench["provenance"]["total_judgment_rows"],
        "agreement": human_bench["provenance"].get("agreement"),
    }
