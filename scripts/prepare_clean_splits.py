"""Build clean, zero-leakage train/val/test splits for both ATS models.

Outputs (does NOT overwrite raw CSVs or legacy split/ folders):
  1. datasets/category_resumes/split_clean/{train,val,test}.csv
     datasets/category_resumes/split_clean/test_pdf_ids.txt
     - Stratified 80/10/10 split of Resume.csv (2,484 resumes, 24 classes)
       so zero test PDFs ever appear in train or val.
     - Optional clean Florex IT augmentation (excludes ambiguous Project_manager
       and conflicting multi-label IDs; saves used IDs to excluded_florex_ids.txt
       so external Florex eval remains 100% unseen).

  2. datasets/score dataset/split_clean/{train,val,test}.csv
     - Strictly entity-disjoint split: unique candidate_id (70/15/15) AND unique
       job_id (70/15/15). Zero resume overlap AND zero JD overlap across splits!
     - Cross-category hard negatives (ats_score=0.20, label=0) sampled strictly
       inside each split's own (C_split, J_split) pool and balanced across JD
       categories so the cross-encoder cannot exploit category-frequency bias.
     - Consistent, drift-free label mapping:
         0 = bad_fit       (ats_score < 0.52)
         1 = potential_fit (0.52 <= ats_score < 0.65)
         2 = good_fit      (ats_score >= 0.65)
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def _clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"&nbsp;|\\xa0", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_category_splits():
    print("=" * 68)
    print("Building clean CategoryEncoder split (zero PDF leakage)")
    print("=" * 68)
    out_dir = ROOT / "datasets/category_resumes/split_clean"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "datasets/category_resumes/Resume.csv")
    df["ID"] = df["ID"].astype(str)
    df["Category"] = df["Category"].astype(str).str.strip()
    df["Resume_str"] = df["Resume_str"].astype(str)

    # Stratified 80 / 10 / 10 on Resume.csv
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, temp_idx = next(sss1.split(df, df["Category"]))
    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(sss2.split(temp_df, temp_df["Category"]))

    tr_df = df.iloc[train_idx][["ID", "Resume_str", "Resume_html", "Category"]].copy()
    va_df = temp_df.iloc[val_rel][["ID", "Resume_str", "Resume_html", "Category"]].copy()
    te_df = temp_df.iloc[test_rel][["ID", "Resume_str", "Resume_html", "Category"]].copy()

    # Double-check zero ID overlap
    assert not (set(tr_df["ID"]) & set(va_df["ID"]))
    assert not (set(tr_df["ID"]) & set(te_df["ID"]))
    assert not (set(va_df["ID"]) & set(te_df["ID"]))

    # Save pure Resume.csv test IDs (for honest PDF deployment eval!)
    test_pdf_ids = sorted(te_df["ID"].tolist())
    (out_dir / "test_pdf_ids.txt").write_text("\n".join(test_pdf_ids), encoding="utf-8")

    # Augment train ONLY with clean Florex IT resumes (no Project_manager, no conflicts)
    # Keep a small clean list of used Florex IDs so external eval can exclude them.
    florex_csv = ROOT / "datasets/category_resumes/florex_resumes.csv"
    used_florex_ids = []
    if florex_csv.exists():
        # Filter strictly to IT rows that are NOT duplicates/conflicting in florex_resumes.csv
        fl = pd.read_csv(florex_csv)
        fl["ID"] = fl["ID"].astype(str)
        dup_ids = set(fl["ID"][fl["ID"].duplicated(keep=False)])
        fl_clean = fl[(~fl["ID"].isin(dup_ids)) & (fl["Category"] == "INFORMATION-TECHNOLOGY")].copy()
        fl_clean = fl_clean.sample(n=min(150, len(fl_clean)), random_state=SEED)
        fl_clean["Resume_html"] = ""
        used_florex_ids = sorted(fl_clean["ID"].tolist())
        # Keep val/test pure Resume.csv so PDF eval mirrors deployment distribution
        tr_aug = pd.concat([tr_df, fl_clean[["ID", "Resume_str", "Resume_html", "Category"]]], ignore_index=True)
    else:
        tr_aug = tr_df

    (out_dir / "excluded_florex_ids.txt").write_text("\n".join(used_florex_ids), encoding="utf-8")
    tr_aug.to_csv(out_dir / "train.csv", index=False)
    va_df.to_csv(out_dir / "val.csv", index=False)
    te_df.to_csv(out_dir / "test.csv", index=False)

    print(f"Saved {out_dir}")
    print(f"  train={len(tr_aug)} (incl. {len(used_florex_ids)} clean Florex IT), val={len(va_df)}, test={len(te_df)}")
    print(f"  overlap train∩val=0, train∩test=0, val∩test=0")


def _score_to_label(score: float) -> tuple[int, str]:
    if score < 0.52:
        return 0, "bad_fit"
    if score < 0.65:
        return 1, "potential_fit"
    return 2, "good_fit"


def _sample_cross_category_negatives(
    cvs_sub: pd.DataFrame,
    jobs_sub: pd.DataFrame,
    existing_pairs: set,
    target_count: int,
    rng: random.Random,
) -> list[dict]:
    """Sample balanced cross-category hard negatives strictly within a split."""
    jobs_by_cat = {cat: grp.to_dict("records") for cat, grp in jobs_sub.groupby("category")}
    cvs_list = cvs_sub.to_dict("records")
    # Also balance by target JD category so no JD category becomes a "negative-only" class
    all_cats = sorted(jobs_by_cat.keys())
    neg_rows = []
    attempts = 0
    max_attempts = target_count * 12

    while len(neg_rows) < target_count and attempts < max_attempts:
        attempts += 1
        cv = cvs_list[rng.randrange(len(cvs_list))]
        cv_cat = cv["inferred_category"]
        other_cats = [c for c in all_cats if c != cv_cat and jobs_by_cat.get(c)]
        if not other_cats:
            continue
        j_cat = other_cats[rng.randrange(len(other_cats))]
        jb = jobs_by_cat[j_cat][rng.randrange(len(jobs_by_cat[j_cat]))]
        pair_key = (cv["candidate_id"], jb["job_id"])
        if pair_key in existing_pairs:
            continue
        existing_pairs.add(pair_key)
        neg_rows.append({
            "resume_text": cv["resume_text"],
            "job_description": jb["job_description"],
            "ats_score": 0.20,
            "label": 0,
            "label_name": "bad_fit",
            "candidate_id": cv["candidate_id"],
            "job_id": jb["job_id"],
            "cv_category": cv_cat,
            "job_category": j_cat,
            "is_synthetic_neg": 1,
        })
    return neg_rows


def build_cross_encoder_splits():
    print("\n" + "=" * 68)
    print("Building strictly entity-disjoint CrossEncoder split")
    print("=" * 68)
    out_dir = ROOT / "datasets/score dataset/split_clean"
    out_dir.mkdir(parents=True, exist_ok=True)

    cv = pd.read_csv(
        ROOT / "datasets/cross_encoder_raw/cv.csv",
        usecols=["candidate_id", "resume_text", "inferred_category"],
    ).dropna(subset=["resume_text"])
    cv["inferred_category"] = cv["inferred_category"].fillna("UNKNOWN").astype(str)
    cv["resume_text"] = cv["resume_text"].astype(str)

    jb = pd.read_csv(
        ROOT / "datasets/cross_encoder_raw/job.csv",
        usecols=["job_id", "job_description", "category"],
    ).dropna(subset=["job_description"])
    jb["category"] = jb["category"].fillna("UNKNOWN").astype(str)
    jb["job_description"] = jb["job_description"].astype(str)

    mt = pd.read_csv(
        ROOT / "datasets/cross_encoder_raw/matches.csv",
        usecols=["candidate_id", "job_id", "final_score"],
    )

    # Deduplicate by exact text hash so no identical text leaks across splits under different IDs
    cv = cv.drop_duplicates(subset=["resume_text"]).reset_index(drop=True)
    jb = jb.drop_duplicates(subset=["job_description"]).reset_index(drop=True)

    # Stratified 70 / 15 / 15 on unique candidates AND unique JDs
    def split_70_15_15(frame: pd.DataFrame, strat_col: str):
        # Merge rare strata (<4) into OTHER for stratified split
        vc = frame[strat_col].value_counts()
        strat = frame[strat_col].where(frame[strat_col].map(vc) >= 4, "OTHER")
        s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
        tr_i, tmp_i = next(s1.split(frame, strat))
        tmp = frame.iloc[tmp_i].reset_index(drop=True)
        tmp_s = strat.iloc[tmp_i].reset_index(drop=True)
        vc2 = tmp_s.value_counts()
        tmp_s = tmp_s.where(tmp_s.map(vc2) >= 2, "OTHER")
        s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
        va_r, te_r = next(s2.split(tmp, tmp_s))
        return frame.iloc[tr_i].copy(), tmp.iloc[va_r].copy(), tmp.iloc[te_r].copy()

    cv_tr, cv_va, cv_te = split_70_15_15(cv, "inferred_category")
    jb_tr, jb_va, jb_te = split_70_15_15(jb, "category")

    # Verify zero ID overlap AND zero text overlap
    for name, a, b, col in [
        ("cv tr∩va", cv_tr, cv_va, "resume_text"),
        ("cv tr∩te", cv_tr, cv_te, "resume_text"),
        ("cv va∩te", cv_va, cv_te, "resume_text"),
        ("jb tr∩va", jb_tr, jb_va, "job_description"),
        ("jb tr∩te", jb_tr, jb_te, "job_description"),
        ("jb va∩te", jb_va, jb_te, "job_description"),
    ]:
        assert not (set(a[col]) & set(b[col])), f"LEAK in {name}!"

    cv_lookup = cv.set_index("candidate_id")
    jb_lookup = jb.set_index("job_id")
    mt_valid = mt[mt["candidate_id"].isin(cv_lookup.index) & mt["job_id"].isin(jb_lookup.index)].copy()

    rng = random.Random(SEED)
    stats = {}
    for split_name, c_sub, j_sub, neg_ratio in [
        ("train", cv_tr, jb_tr, 0.30),
        ("val", cv_va, jb_va, 0.30),
        ("test", cv_te, jb_te, 0.30),
    ]:
        c_ids = set(c_sub["candidate_id"])
        j_ids = set(j_sub["job_id"])
        m_sub = mt_valid[mt_valid["candidate_id"].isin(c_ids) & mt_valid["job_id"].isin(j_ids)].copy()

        existing_pairs = set(zip(m_sub["candidate_id"], m_sub["job_id"]))
        m_sub["resume_text"] = m_sub["candidate_id"].map(cv_lookup["resume_text"])
        m_sub["job_description"] = m_sub["job_id"].map(jb_lookup["job_description"])
        m_sub["cv_category"] = m_sub["candidate_id"].map(cv_lookup["inferred_category"])
        m_sub["job_category"] = m_sub["job_id"].map(jb_lookup["category"])
        m_sub["ats_score"] = m_sub["final_score"].astype(float)
        labels = m_sub["ats_score"].map(_score_to_label)
        m_sub["label"] = [l[0] for l in labels]
        m_sub["label_name"] = [l[1] for l in labels]
        m_sub["is_synthetic_neg"] = 0

        keep_cols = [
            "resume_text", "job_description", "ats_score", "label", "label_name",
            "candidate_id", "job_id", "cv_category", "job_category", "is_synthetic_neg",
        ]
        pos_df = m_sub[keep_cols]

        n_neg = max(200, int(len(pos_df) * neg_ratio))
        neg_rows = _sample_cross_category_negatives(c_sub, j_sub, existing_pairs, n_neg, rng)
        neg_df = pd.DataFrame(neg_rows, columns=keep_cols)

        full = pd.concat([pos_df, neg_df], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        full.to_csv(out_dir / f"{split_name}.csv", index=False)

        stats[split_name] = {
            "total": len(full),
            "real_pairs": len(pos_df),
            "cross_cat_negatives": len(neg_df),
            "unique_candidates": int(full["candidate_id"].nunique()),
            "unique_jobs": int(full["job_id"].nunique()),
            "label_counts": {str(k): int(v) for k, v in full["label"].value_counts().sort_index().items()},
            "neg_by_job_cat": {str(k): int(v) for k, v in neg_df["job_category"].value_counts().to_dict().items()},
        }
        print(f"  {split_name}: total={len(full)} (real={len(pos_df)}, neg={len(neg_df)}), labels={stats[split_name]['label_counts']}")

    # Final cross-split leakage check
    tr_check = pd.read_csv(out_dir / "train.csv", usecols=["candidate_id", "job_id", "resume_text", "job_description"])
    va_check = pd.read_csv(out_dir / "val.csv", usecols=["candidate_id", "job_id", "resume_text", "job_description"])
    te_check = pd.read_csv(out_dir / "test.csv", usecols=["candidate_id", "job_id", "resume_text", "job_description"])
    for a_name, a, b_name, b in [("train", tr_check, "val", va_check), ("train", tr_check, "test", te_check), ("val", va_check, "test", te_check)]:
        r_ov = len(set(a["resume_text"]) & set(b["resume_text"]))
        j_ov = len(set(a["job_description"]) & set(b["job_description"]))
        print(f"  LEAKAGE CHECK {a_name}∩{b_name}: resumes={r_ov}, jds={j_ov}")
        assert r_ov == 0 and j_ov == 0

    (out_dir / "split_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    build_category_splits()
    build_cross_encoder_splits()
