"""Offline tests for Phase 2 benchmark validation, blind export, and human-judgment import."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

from config import config
from scripts.phase2.benchmark import (
    BenchmarkValidationError,
    build_human_benchmark,
    convert_judgments_to_benchmark,
    export_blind_labeling_sheet,
    import_human_judgments,
    load_benchmark,
    validate_benchmark,
)

ROOT = Path(__file__).resolve().parents[2]
SYNTH_PATH = ROOT / "benchmarks" / "phase2" / "synthetic_benchmark.json"


def test_checked_in_synthetic_benchmark_is_valid_and_never_human():
    allowed = set(config["categories"]["name_to_id"].keys())
    bench = load_benchmark(SYNTH_PATH, allowed_categories=allowed)
    assert bench["source"] == "synthetic_authored"
    assert bench["is_human_judgment"] is False
    assert bench["provenance"]["human_adjudicated"] is False
    assert bench["provenance"]["contains_private_data"] is False
    assert len(bench["queries"]) == 6
    for q in bench["queries"]:
        assert len(q["candidates"]) == 10
        assert {c["relevance_grade"] for c in q["candidates"]} == {0, 1, 2, 3}
        for c in q["candidates"]:
            assert c["relevance_source"] == "synthetic_authored"
            assert c["is_human_judgment"] is False


def test_validator_rejects_synthetic_labeled_as_human_and_malformed_rows():
    base = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))

    spoof_top = copy.deepcopy(base)
    spoof_top["is_human_judgment"] = True
    with pytest.raises(BenchmarkValidationError, match="cannot set is_human_judgment=true"):
        validate_benchmark(spoof_top)

    spoof_cand = copy.deepcopy(base)
    spoof_cand["queries"][0]["candidates"][0]["is_human_judgment"] = True
    with pytest.raises(BenchmarkValidationError, match="synthetic"):
        validate_benchmark(spoof_cand)

    bad_grade = copy.deepcopy(base)
    bad_grade["queries"][0]["candidates"][0]["relevance_grade"] = 5
    with pytest.raises(BenchmarkValidationError, match="relevance_grade"):
        validate_benchmark(bad_grade)

    dup_cand = copy.deepcopy(base)
    dup_cand["queries"][0]["candidates"][1]["candidate_id"] = dup_cand["queries"][0]["candidates"][0]["candidate_id"]
    with pytest.raises(BenchmarkValidationError, match="Duplicate candidate_id"):
        validate_benchmark(dup_cand)

    private_flag = copy.deepcopy(base)
    private_flag["provenance"]["contains_private_data"] = True
    with pytest.raises(BenchmarkValidationError, match="contains_private_data"):
        validate_benchmark(private_flag)


def test_blind_export_strips_labels_and_is_reproducible(tmp_path: Path):
    bench = load_benchmark(SYNTH_PATH)
    s1, k1 = tmp_path / "sheet1.csv", tmp_path / "key1.json"
    s2, k2 = tmp_path / "sheet2.csv", tmp_path / "key2.json"

    export_blind_labeling_sheet(bench, s1, k1, seed=123)
    export_blind_labeling_sheet(bench, s2, k2, seed=123)
    assert s1.read_text(encoding="utf-8") == s2.read_text(encoding="utf-8")
    assert k1.read_text(encoding="utf-8") == k2.read_text(encoding="utf-8")

    with s1.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert set(reader.fieldnames or []) == {
            "query_id", "job_category", "job_description", "item_id", "resume_text"
        }
        rows = list(reader)
    assert len(rows) == 60
    assert "relevance_grade" not in (reader.fieldnames or [])
    assert "difficulty_tag" not in (reader.fieldnames or [])


def test_import_human_judgments_valid_csv_and_jsonl_with_agreement(tmp_path: Path):
    bench = load_benchmark(SYNTH_PATH)
    sheet = tmp_path / "blind.csv"
    key = tmp_path / "key.json"
    export_blind_labeling_sheet(bench, sheet, key, seed=99)

    with sheet.open("r", encoding="utf-8", newline="") as f:
        sample_rows = list(csv.DictReader(f))[:4]

    csv_path = tmp_path / "judgments.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "item_id", "annotator_id", "grade", "source", "rationale"])
        w.writeheader()
        for idx, r in enumerate(sample_rows):
            w.writerow({"query_id": r["query_id"], "item_id": r["item_id"], "annotator_id": "ann_a", "grade": idx, "source": "human_adjudicated", "rationale": "ok"})
            # Annotator B agrees on 3/4, differs by 2 on index 3
            g_b = idx if idx < 3 else 1
            w.writerow({"query_id": r["query_id"], "item_id": r["item_id"], "annotator_id": "ann_b", "grade": g_b, "source": "human_adjudicated", "rationale": "ok"})

    imported = import_human_judgments(csv_path, key)
    assert imported["is_human_judgment"] is True
    assert imported["accepted_rows"] == 8
    assert imported["unique_items_labeled"] == 4
    assert imported["agreement"]["annotator_count"] == 2
    assert imported["agreement"]["adjudication_needed_diff_ge_2"] == 1
    assert imported["agreement"]["pairwise"][0]["exact_agreement"] == pytest.approx(0.75)
    assert imported["agreement"]["pairwise"][0]["quadratic_weighted_kappa"] is not None

    # JSONL support
    jsonl_path = tmp_path / "judgments.jsonl"
    jsonl_path.write_text(
        "\n".join(
            json.dumps({"query_id": r["query_id"], "item_id": r["item_id"], "annotator_id": "ann_a", "grade": 2, "source": "human_adjudicated"})
            for r in sample_rows[:2]
        ),
        encoding="utf-8",
    )
    imported_jl = import_human_judgments(jsonl_path, key)
    assert imported_jl["accepted_rows"] == 2


def test_import_human_judgments_rejects_bad_rows(tmp_path: Path):
    bench = load_benchmark(SYNTH_PATH)
    sheet = tmp_path / "blind.csv"
    key = tmp_path / "key.json"
    export_blind_labeling_sheet(bench, sheet, key, seed=7)
    with sheet.open("r", encoding="utf-8", newline="") as f:
        first = next(csv.DictReader(f))

    # Reject synthetic source pretending to be imported human judgment
    bad_src = tmp_path / "bad_src.csv"
    with bad_src.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "item_id", "annotator_id", "grade", "source"])
        w.writeheader()
        w.writerow({"query_id": first["query_id"], "item_id": first["item_id"], "annotator_id": "a1", "grade": 3, "source": "synthetic_authored"})
    with pytest.raises(BenchmarkValidationError, match="human_adjudicated"):
        import_human_judgments(bad_src, key)

    # Reject duplicate annotator judgment
    dup = tmp_path / "dup.csv"
    with dup.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "item_id", "annotator_id", "grade", "source"])
        w.writeheader()
        for _ in range(2):
            w.writerow({"query_id": first["query_id"], "item_id": first["item_id"], "annotator_id": "a1", "grade": 2, "source": "human_adjudicated"})
    with pytest.raises(BenchmarkValidationError, match="duplicate"):
        import_human_judgments(dup, key)

    # Reject malformed JSONL
    bad_jl = tmp_path / "bad.jsonl"
    bad_jl.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="Malformed JSONL"):
        import_human_judgments(bad_jl, key)

    # Reject missing required columns
    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("query_id,item_id,grade\nq,i,2\n", encoding="utf-8")
    with pytest.raises(BenchmarkValidationError, match="missing required columns"):
        import_human_judgments(bad_cols, key)


def test_validator_rejects_human_benchmark_with_synthetic_or_inconsistent_flags():
    base = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))
    human = copy.deepcopy(base)
    human["source"] = "human_adjudicated"
    human["is_human_judgment"] = True
    human["provenance"]["human_adjudicated"] = True
    human["provenance"]["annotator_count"] = 2
    for q in human["queries"]:
        for c in q["candidates"]:
            c["relevance_source"] = "human_adjudicated"
            c["is_human_judgment"] = True
    assert validate_benchmark(human)["source"] == "human_adjudicated"

    # Candidate still tagged synthetic_authored inside human benchmark
    mixed_src = copy.deepcopy(human)
    mixed_src["queries"][0]["candidates"][0]["relevance_source"] = "synthetic_authored"
    mixed_src["queries"][0]["candidates"][0]["is_human_judgment"] = False
    with pytest.raises(BenchmarkValidationError, match="cannot contain synthetic"):
        validate_benchmark(mixed_src)

    # Candidate tagged human_adjudicated with is_human_judgment=False
    inconsistent = copy.deepcopy(human)
    inconsistent["queries"][0]["candidates"][0]["is_human_judgment"] = False
    with pytest.raises(BenchmarkValidationError, match="must set is_human_judgment=true"):
        validate_benchmark(inconsistent)

    # Top-level human_adjudicated with annotator_count=0
    zero_ann = copy.deepcopy(human)
    zero_ann["provenance"]["annotator_count"] = 0
    with pytest.raises(BenchmarkValidationError, match="annotator_count"):
        validate_benchmark(zero_ann)

    # Synthetic benchmark with human candidate source
    synth_mixed = copy.deepcopy(base)
    synth_mixed["queries"][0]["candidates"][0]["relevance_source"] = "human_adjudicated"
    synth_mixed["queries"][0]["candidates"][0]["is_human_judgment"] = True
    with pytest.raises(BenchmarkValidationError, match="cannot contain human-tagged"):
        validate_benchmark(synth_mixed)


def test_convert_complete_unambiguous_adjudication_and_reject_invalid(tmp_path: Path):
    # Use a tiny 1-query, 2-candidate synthetic test fixture (not real human data)
    base_bench = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))
    mini = copy.deepcopy(base_bench)
    mini["benchmark_id"] = "mini-test-fixture"
    mini["queries"] = [mini["queries"][0]]
    mini["queries"][0]["candidates"] = mini["queries"][0]["candidates"][:4]
    mini_path = tmp_path / "mini_base.json"
    mini_path.write_text(json.dumps(mini), encoding="utf-8")

    sheet = tmp_path / "blind.csv"
    key = tmp_path / "key.json"
    export_blind_labeling_sheet(mini, sheet, key, seed=11)
    with sheet.open("r", encoding="utf-8", newline="") as f:
        sheet_rows = list(csv.DictReader(f))

    # 1. Complete unambiguous multi-annotator set succeeds
    good_csv = tmp_path / "complete_good.csv"
    assigned_grades = [3, 2, 1, 0]
    with good_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "item_id", "annotator_id", "grade", "source", "rationale"])
        w.writeheader()
        for row, grade in zip(sheet_rows, assigned_grades):
            for ann in ("ann_1", "ann_2"):
                w.writerow({
                    "query_id": row["query_id"],
                    "item_id": row["item_id"],
                    "annotator_id": ann,
                    "grade": grade,
                    "source": "human_adjudicated",
                    "rationale": f"agreed grade {grade}",
                })

    out_bench = tmp_path / "human_bench.json"
    summary = convert_judgments_to_benchmark(mini_path, good_csv, key, out_bench)
    assert summary["validation"]["source"] == "human_adjudicated"
    assert summary["annotator_count"] == 2
    converted = load_benchmark(out_bench)
    assert converted["is_human_judgment"] is True
    assert converted["provenance"]["human_adjudicated"] is True
    assert converted["provenance"]["derived_from_benchmark_id"] == "mini-test-fixture"
    for c in converted["queries"][0]["candidates"]:
        assert c["relevance_source"] == "human_adjudicated"
        assert c["is_human_judgment"] is True

    # 2. Missing item rejected for conversion (while partial import still succeeds for agreement)
    partial_csv = tmp_path / "partial.csv"
    with partial_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "item_id", "annotator_id", "grade", "source"])
        w.writeheader()
        for row, grade in zip(sheet_rows[:2], [3, 1]):
            w.writerow({"query_id": row["query_id"], "item_id": row["item_id"], "annotator_id": "ann_1", "grade": grade, "source": "human_adjudicated"})
    assert import_human_judgments(partial_csv, key)["unique_items_labeled"] == 2
    with pytest.raises(BenchmarkValidationError, match="Incomplete adjudication set"):
        convert_judgments_to_benchmark(mini_path, partial_csv, key, tmp_path / "should_fail.json")

    # 3. Conflicting grades rejected
    conflict_csv = tmp_path / "conflict.csv"
    with conflict_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "item_id", "annotator_id", "grade", "source"])
        w.writeheader()
        for idx, (row, grade) in enumerate(zip(sheet_rows, assigned_grades)):
            w.writerow({"query_id": row["query_id"], "item_id": row["item_id"], "annotator_id": "ann_1", "grade": grade, "source": "human_adjudicated"})
            w.writerow({"query_id": row["query_id"], "item_id": row["item_id"], "annotator_id": "ann_2", "grade": (grade if idx != 0 else 0), "source": "human_adjudicated"})
    with pytest.raises(BenchmarkValidationError, match="conflicting grades"):
        convert_judgments_to_benchmark(mini_path, conflict_csv, key, tmp_path / "should_fail2.json")

    # 4. Mismatched benchmark_id rejected
    imported_good = import_human_judgments(good_csv, key)
    wrong_id = copy.deepcopy(imported_good)
    wrong_id["benchmark_id"] = "other-benchmark"
    with pytest.raises(BenchmarkValidationError, match="Benchmark ID mismatch"):
        build_human_benchmark(mini, wrong_id)

    # 5. Mismatched candidate_id rejected
    wrong_cand = copy.deepcopy(imported_good)
    wrong_cand["judgments"][0]["candidate_id"] = "nonexistent_cand"
    with pytest.raises(BenchmarkValidationError, match="mismatched"):
        build_human_benchmark(mini, wrong_cand)

    # 6. Mismatched blind key entries rejected
    key_data = json.loads(key.read_text(encoding="utf-8"))
    first_key = next(iter(key_data["entries"]))
    del key_data["entries"][first_key]
    with pytest.raises(BenchmarkValidationError, match="Blind key mismatch"):
        build_human_benchmark(mini, imported_good, key_entries=key_data["entries"])


def test_trackable_template_csv_example_and_schema_valid():
    tmpl = ROOT / "benchmarks" / "phase2" / "human_judgments.template.csv.example"
    assert tmpl.exists()
    header = tmpl.read_text(encoding="utf-8").strip().split(",")
    assert {"query_id", "item_id", "annotator_id", "grade", "source"}.issubset(header)
    schema = json.loads((ROOT / "benchmarks" / "phase2" / "schema.json").read_text(encoding="utf-8"))
    assert len(schema["allOf"]) == 2
