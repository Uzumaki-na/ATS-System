"""Component and full-pool ranking metrics for TriadRank ATS.

Computes EVERY metric in one reproducible GPU run using the exact same
candidate pools and retrained checkpoints:
  1. CategoryEncoder on unseen split_clean/test.csv + temperature calibration
  2. CategoryEncoder on STRICTLY unseen real PDFs (split_clean/test_pdf_ids.txt)
     -> overwrites checkpoints/category_encoder/pdf_deployment_eval.json honestly
  3. CategoryEncoder on unseen clean Florex IT resumes (0 overlap, no PM)
  4. SkillTrie (post-fix + alias stoplist) vs regex on 100 Florex IT resumes
  5. CrossEncoder on entity-disjoint split_clean/test.csv (token_type_ids=True)
  6. CrossEncoder on unseen Florex IT x {IT, BD, Chef, Accountant} (pooled d)
  7. End-to-end 3-Tier TriadRank (weighted mode) vs BM25Okapi vs TF-IDF (1g/1-2g)
     across the exact 10-category x {near, far} matrix on real PDFs
     -> writes evaluation_report.json, evaluation_report.csv, reports/baselines.json
  8. Strictly held-out 24-way PDF retrieval across ten job queries
  9. Writes consolidated reports/all_metrics_summary.json

The mixed-category matrix includes training documents. The held-out pool is
reported separately. Both run production inference with retrieval uncapped
so ranking policies can be compared on identical candidates.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pypdf import PdfReader
from scipy import stats as scipy_stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import config
from data.loaders import clean_pdf_text
from data.pdf_processing import PDFProcessingConfig, PDFTextExtractor
from pipeline.inference import TriadRankPipeline
from models.skill_trie import SkillTrie
from scripts.eval_baselines import BM25Okapi, binary_ranking_metrics, score_bm25, score_tfidf
from scripts.eval_rank_pdfs import (
    MATRIX_DISTRACTORS,
    MATRIX_JOB_CATEGORIES,
    _default_jd_for_category,
    _list_pdf_paths,
    _read_jd_from_dir,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

REGEX_SKILL_PATTERNS = [
    r"\b(python|java|javascript|typescript|c\+\+|c#|ruby|go|rust|scala|kotlin|swift|php|perl|r)\b",
    r"\b(pandas|numpy|scipy|matplotlib|tensorflow|pytorch|keras)\b",
    r"\b(django|flask|fastapi|spring|react|angular|vue|node\.js|express)\b",
    r"\b(laravel|symfony|rails|asp\.net|next\.js|nuxt)\b",
    r"\b(sql|mysql|postgresql|mongodb|redis|elasticsearch|oracle|sqlite)\b",
    r"\b(cassandra|dynamodb|firebase|postgis|neo4j)\b",
    r"\b(git|docker|kubernetes|jenkins|aws|azure|gcp|terraform|ansible)\b",
    r"\b(jira|confluence|figma|sketch|postman|swagger)\b",
    r"\b(leadership|communication|teamwork|problem.solving|project.management)\b",
    r"\b(analytical|critical.thinking|time.management|agile|scrum)\b",
    r"\b(aws certified|azure certified|google cloud|gcp|pmp|cissp|scrum master)\b",
]


def clean_text(text: str) -> str:
    t = re.sub(r"<[^>]+>", " ", str(text or ""))
    t = re.sub(r"&nbsp;|\\xa0", " ", t)
    t = re.sub(r"&amp;", "&", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_pdf_text(path: str) -> str:
    try:
        reader = PdfReader(path)
        parts = [p.extract_text() or "" for p in reader.pages]
        return clean_text("\n".join(parts))
    except Exception:
        return ""


def score_pool(ranker: TriadRankPipeline, jd: str, category: str, candidates: list[dict]) -> list[dict]:
    """Compare policies using the exact same production features and model outputs."""
    labels = {c["id"]: c["true_category"] for c in candidates}
    results = ranker.rank_candidates(jd, category, candidates, top_k=len(candidates))
    if len(results) != len(candidates) or len(labels) != len(candidates):
        raise ValueError("Full-pool comparison requires unique IDs and uncapped retrieval")
    scored = []
    for result in results:
        factor = result.metadata["penalty_factor"]
        scores = {
            mode: ranker.policy.explain(result.features, factor, result.raw_score, mode).total
            for mode in ("weighted", "legacy", "coverage")
        }
        scored.append({
            "candidate_id": result.candidate_id,
            "true_category": labels[result.candidate_id],
            "final_score": scores["weighted"],
            "legacy_score": scores["legacy"],
            "coverage_score": scores["coverage"],
            "raw_score": result.raw_score,
            "label": result.label,
            "label_probabilities": result.label_probabilities,
            "category": {
                "match": result.category_match,
                "predicted": result.category_predicted,
                "confidence": result.category_confidence,
            },
            "penalty_factor": factor,
            "skill_overlap": result.skill_overlap,
            "skill_coverage": result.features.skill_coverage,
            "keyword_overlap": result.keyword_overlap,
            "n_skills": len(result.ner_skills),
        })
    return sorted(scored, key=lambda row: row["final_score"], reverse=True)


def compute_ece(probs: np.ndarray, preds: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    correct = (preds == targets).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / len(targets)) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(targets, dtype=torch.long)
    res = minimize_scalar(lambda t: float(F.cross_entropy(lt / t, yt).item()), bounds=(0.5, 5.0), method="bounded")
    return float(res.x)


def batch_cat_predict(model, tokenizer, texts: list[str], bs: int = 128):
    all_logits = []
    for i in range(0, len(texts), bs):
        enc = tokenizer(texts[i : i + bs], truncation=True, max_length=256, padding=True, return_tensors="pt")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE == "cuda")):
            out = model(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE))
        all_logits.append(out["logits"].float().cpu().numpy())
    logits = np.vstack(all_logits)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    preds = probs.argmax(axis=1)
    return logits, probs, preds


def batch_ce_predict(model, tokenizer, pairs: list[tuple[str, str]], bs: int = 64):
    all_scores, all_probs, all_preds = [], [], []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i : i + bs]
        r_list = [p[0][:2800] for p in chunk]
        j_list = [p[1][:1800] for p in chunk]
        enc = tokenizer(r_list, j_list, truncation="longest_first", max_length=384, padding=True, return_tensors="pt")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE == "cuda")):
            pred = model.predict(
                enc["input_ids"].to(DEVICE),
                enc["attention_mask"].to(DEVICE),
                token_type_ids=enc["token_type_ids"].to(DEVICE),
            )
        all_scores.extend(pred["score"].float().cpu().tolist())
        all_probs.append(pred["probabilities"].float().cpu().numpy())
        all_preds.extend(pred["predicted_class"].cpu().tolist())
    return np.asarray(all_scores), np.vstack(all_probs), np.asarray(all_preds)


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main():
    t_all = time.time()
    git_sha = get_git_sha()
    print(f"Running full metrics suite on device={DEVICE}, dtype={AMP_DTYPE}, git={git_sha}")

    ranker = TriadRankPipeline(
        model1_path=config["models"]["cross_encoder"]["save_path"],
        model2_path=config["models"]["category_encoder"]["save_path"],
        model3_spacy_model=config["models"]["extractor"]["spacy_model"],
        category_penalty=config["penalties"]["category_mismatch"],
        device=DEVICE,
    )
    # This suite compares full pools. eval_rank_pdfs exercises the deployed shortlist.
    ranker.retrieval_k = None
    ranker.scoring_mode = "weighted"
    cat_model, cat_tok = ranker.model2, ranker._cat_tokenizer
    ce_model, ce_tok = ranker.model1, ranker._cross_tokenizer
    trie = SkillTrie(str(ROOT / "data/skill_db.json"))
    id_to_name = cat_model.id_to_name
    name_to_id = cat_model.category_to_idx

    summary = {"generated_at": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha, "device": DEVICE}

    # ── 1. CategoryEncoder on unseen split_clean/test.csv ──
    print("\n[1/7] CategoryEncoder on unseen split_clean/test.csv...")
    split_cat = ROOT / "datasets/category_resumes/split_clean"
    va_df = pd.read_csv(split_cat / "val.csv")
    te_df = pd.read_csv(split_cat / "test.csv")
    va_lg, va_pr, va_pd = batch_cat_predict(cat_model, cat_tok, [clean_text(t) for t in va_df["Resume_str"]])
    va_y = np.array([name_to_id[c] for c in va_df["Category"]])
    temp = fit_temperature(va_lg, va_y)

    te_lg, te_pr, te_pd = batch_cat_predict(cat_model, cat_tok, [clean_text(t) for t in te_df["Resume_str"]])
    te_y = np.array([name_to_id[c] for c in te_df["Category"]])
    te_cal_pr = torch.softmax(torch.tensor(te_lg) / temp, dim=-1).numpy()
    summary["category_test_csv"] = {
        "n": len(te_df),
        "accuracy": round(float(accuracy_score(te_y, te_pd)), 4),
        "f1_macro": round(float(f1_score(te_y, te_pd, average="macro")), 4),
        "f1_weighted": round(float(f1_score(te_y, te_pd, average="weighted")), 4),
        "val_loss": round(float(F.cross_entropy(torch.tensor(va_lg), torch.tensor(va_y)).item()), 4),
        "test_loss": round(float(F.cross_entropy(torch.tensor(te_lg), torch.tensor(te_y)).item()), 4),
        "avg_conf": round(float(te_pr.max(axis=1).mean()), 4),
        "ece_raw": round(compute_ece(te_pr, te_pd, te_y), 4),
        "temperature": round(temp, 4),
        "ece_calibrated": round(compute_ece(te_cal_pr, te_cal_pr.argmax(axis=1), te_y), 4),
    }
    print(" ", summary["category_test_csv"])

    # ── 2. CategoryEncoder on STRICTLY unseen real PDFs ──
    print("\n[2/7] CategoryEncoder on STRICTLY unseen real PDFs (test_pdf_ids.txt)...")
    test_pdf_ids = set((split_cat / "test_pdf_ids.txt").read_text(encoding="utf-8").splitlines())
    pdf_root = ROOT / "datasets/resume_pdfs"
    pdf_texts, pdf_targets, pdf_ids = [], [], []
    pdf_errs = 0
    for pdf_path in sorted(pdf_root.rglob("*.pdf")):
        if pdf_path.stem not in test_pdf_ids:
            continue
        cat_name = pdf_path.parent.name
        if cat_name not in name_to_id:
            continue
        txt = extract_pdf_text(str(pdf_path))
        if len(txt) < 30:
            pdf_errs += 1
            continue
        pdf_texts.append(txt)
        pdf_targets.append(name_to_id[cat_name])
        pdf_ids.append(pdf_path.stem)

    pdf_lg, pdf_pr, pdf_pd = batch_cat_predict(cat_model, cat_tok, pdf_texts)
    pdf_y = np.asarray(pdf_targets)
    per_class = {}
    for cid in sorted(id_to_name.keys()):
        tot = int((pdf_y == cid).sum())
        corr = int(((pdf_y == cid) & (pdf_pd == cid)).sum())
        pred_n = int((pdf_pd == cid).sum())
        prec = corr / pred_n if pred_n else 0.0
        rec = corr / tot if tot else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[id_to_name[cid]] = {
            "total": tot, "correct": corr,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        }
    pdf_eval = {
        "eval_type": "category_encoder_unseen_pdf_deployment_eval",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "split": "datasets/category_resumes/split_clean/test_pdf_ids.txt (0% training overlap)",
        "total_pdfs": len(test_pdf_ids),
        "valid_predictions": len(pdf_y),
        "extraction_errors": pdf_errs,
        "accuracy": round(float(accuracy_score(pdf_y, pdf_pd)), 6),
        "macro_f1": round(float(f1_score(pdf_y, pdf_pd, average="macro")), 6),
        "weighted_f1": round(float(f1_score(pdf_y, pdf_pd, average="weighted")), 6),
        "avg_confidence": round(float(pdf_pr.max(axis=1).mean()), 6),
        "ece_10bin": round(compute_ece(pdf_pr, pdf_pd, pdf_y), 6),
        "num_classes": len(id_to_name),
        "max_seq_length": 256,
        "device": DEVICE,
        "pretrained_model": "distilbert-base-uncased",
        "per_class_metrics": per_class,
        "confusion_matrix": confusion_matrix(pdf_y, pdf_pd, labels=list(range(len(id_to_name)))).tolist(),
    }
    (ROOT / "checkpoints/category_encoder/pdf_deployment_eval.json").write_text(
        json.dumps(pdf_eval, indent=2), encoding="utf-8"
    )
    summary["category_unseen_pdfs"] = {
        k: pdf_eval[k] for k in ("total_pdfs", "valid_predictions", "extraction_errors", "accuracy", "macro_f1", "weighted_f1", "avg_confidence", "ece_10bin")
    }
    print(" ", summary["category_unseen_pdfs"])

    # ── 3. CategoryEncoder on unseen clean Florex IT ──
    print("\n[3/7] CategoryEncoder on unseen clean Florex IT...")
    excl = set((split_cat / "excluded_florex_ids.txt").read_text(encoding="utf-8").splitlines())
    fl_df = pd.read_csv(ROOT / "datasets/category_resumes/florex_resumes.csv")
    fl_df["ID"] = fl_df["ID"].astype(str)
    dup_ids = set(fl_df["ID"][fl_df["ID"].duplicated(keep=False)])
    fl_it = fl_df[(~fl_df["ID"].isin(excl)) & (~fl_df["ID"].isin(dup_ids)) & (fl_df["Category"] == "INFORMATION-TECHNOLOGY")].copy()
    fl_it_texts = [clean_text(t) for t in fl_it["Resume_str"]]
    _, fl_pr, fl_pd = batch_cat_predict(cat_model, cat_tok, fl_it_texts)
    it_id = name_to_id["INFORMATION-TECHNOLOGY"]
    bd_id = name_to_id["BUSINESS-DEVELOPMENT"]
    summary["category_unseen_florex_it"] = {
        "n": len(fl_it),
        "it_accuracy": round(float((fl_pd == it_id).mean()), 4),
        "misclassified_as_bd": int((fl_pd == bd_id).sum()),
        "bd_error_rate_pct": round(100.0 * float((fl_pd == bd_id).mean()), 2),
        "avg_conf": round(float(fl_pr.max(axis=1).mean()), 4),
        "top_predictions": dict(Counter(id_to_name[int(x)] for x in fl_pd).most_common(5)),
    }
    print(" ", summary["category_unseen_florex_it"])

    # ── 4. SkillTrie (post-fix + stoplist) vs regex on 100 Florex IT ──
    print("\n[4/7] SkillTrie post-fix vs regex on 100 unseen Florex IT resumes...")
    it_100 = fl_it_texts[:100]
    trie_counts, regex_counts = [], []
    sub_fps = 0
    ambig_hits = Counter()
    ambig_set = {"less", "cv", "next", "rest", "spring", "es", "tf"}
    for t in it_100:
        ms = trie.match(t)
        trie_counts.append(len(ms))
        tl = t.lower()
        for m in ms:
            al = m["match"].lower()
            if al in ambig_set:
                ambig_hits[al] += 1
            if al and not re.search(rf"(?<![a-z0-9_]){re.escape(al)}(?![a-z0-9_])", tl):
                sub_fps += 1
        rx = set()
        for pat in REGEX_SKILL_PATTERNS:
            for hit in re.findall(pat, tl):
                rx.add(hit)
        regex_counts.append(len(rx))
    summary["skill_trie_post_fix"] = {
        "n_resumes": len(it_100),
        "skills_in_db": trie.skill_count,
        "aliases_in_db": len(trie._canonical),
        "trie_avg": round(float(np.mean(trie_counts)), 2),
        "trie_median": float(np.median(trie_counts)),
        "trie_std": round(float(np.std(trie_counts)), 2),
        "trie_min": int(min(trie_counts)),
        "trie_max": int(max(trie_counts)),
        "regex_avg": round(float(np.mean(regex_counts)), 2),
        "regex_median": float(np.median(regex_counts)),
        "coverage_multiplier": round(float(np.mean(trie_counts) / max(np.mean(regex_counts), 1e-6)), 2),
        "substring_fps": sub_fps,
        "ambiguous_alias_hits": dict(ambig_hits),
    }
    print(" ", summary["skill_trie_post_fix"])

    # ── 5. CrossEncoder on entity-disjoint split_clean/test.csv ──
    print("\n[5/7] CrossEncoder on entity-disjoint split_clean/test.csv...")
    ce_test_df = pd.read_csv(ROOT / "datasets/score dataset/split_clean/test.csv")
    ce_pairs = list(zip(ce_test_df["resume_text"].astype(str).map(clean_text), ce_test_df["job_description"].astype(str).map(clean_text)))
    ce_sc, ce_pr, ce_pd = batch_ce_predict(ce_model, ce_tok, ce_pairs)
    ce_y = ce_test_df["label"].astype(int).to_numpy()
    ce_t = ce_test_df["ats_score"].astype(float).to_numpy()
    summary["cross_encoder_entity_disjoint_test"] = {
        "n": len(ce_test_df),
        "accuracy": round(float(accuracy_score(ce_y, ce_pd)), 4),
        "f1_macro": round(float(f1_score(ce_y, ce_pd, average="macro")), 4),
        "f1_weighted": round(float(f1_score(ce_y, ce_pd, average="weighted")), 4),
        "mse": round(float(mean_squared_error(ce_t, ce_sc)), 6),
        "mae": round(float(mean_absolute_error(ce_t, ce_sc)), 6),
        "true_counts": {str(k): int(v) for k, v in sorted(Counter(ce_y.tolist()).items())},
        "pred_counts": {str(k): int(v) for k, v in sorted(Counter(ce_pd.tolist()).items())},
        "mean_p_good_fit": round(float(ce_pr[:, 2].mean()), 4),
    }
    print(" ", summary["cross_encoder_entity_disjoint_test"])

    # ── 6. CrossEncoder on unseen Florex OOD (4 JDs, pooled Cohen's d) ──
    print("\n[6/7] CrossEncoder on unseen Florex IT x {IT, BD, Chef, Acc}...")
    fl_400 = fl_it_texts[:400]
    jds = {
        "IT": "Senior Software Engineer — build scalable distributed systems. Python, Java, or Go. Cloud-native (AWS/GCP), containers (Docker/Kubernetes), CI/CD. Strong CS fundamentals and system design.",
        "BD": "Project Manager — lead cross-functional initiatives, manage timelines, budgets, stakeholder communication. PMP certification preferred. Agile/Scrum experience.",
        "CHEF": "Executive Chef — menu planning, kitchen brigade leadership, culinary inventory, food safety compliance, fine dining plating.",
        "ACC": "Senior Accountant — GAAP, general ledger, month-end close, reconciliations, financial reporting, QuickBooks, Excel, audit support. CPA preferred.",
    }
    fl_scores = {}
    fl_ood = {}
    for k, jd in jds.items():
        sc, pr, pd_cls = batch_ce_predict(ce_model, ce_tok, [(t, jd) for t in fl_400])
        fl_scores[k] = sc
        fl_ood[f"IT_x_{k}"] = {
            "mean": round(float(sc.mean()), 4),
            "std": round(float(sc.std()), 4),
            "labels": {str(c): int(v) for c, v in sorted(Counter(pd_cls.tolist()).items())},
            "mean_p_good_fit": round(float(pr[:, 2].mean()), 4),
        }
    for comp in ("BD", "CHEF", "ACC"):
        a, b = fl_scores["IT"], fl_scores[comp]
        t_stat, p_val = scipy_stats.ttest_ind(a, b)
        ps = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        fl_ood[f"IT_vs_{comp}"] = {
            "t": round(float(t_stat), 3),
            "p": float(p_val),
            "pooled_d": round(float((a.mean() - b.mean()) / max(ps, 1e-12)), 4),
        }
    summary["cross_encoder_florex_ood"] = fl_ood
    print(" ", json.dumps(fl_ood, indent=2))

    # ── 7. End-to-end 3-Tier TriadRank vs BM25 / TF-IDF on real PDFs ──
    print("\n[7/7] End-to-end 20-run PDF ranking matrix (TriadRank weighted vs BM25 / TF-IDF)...")
    # Match /rank/pdf extraction and cleaning without writing résumé text to disk.
    pdf_extractor = PDFTextExtractor(PDFProcessingConfig(cache_enabled=False))
    pdf_cache: dict[str, str] = {}
    def get_pdf(p: str) -> str:
        if p not in pdf_cache:
            pdf_cache[p] = clean_pdf_text(pdf_extractor.extract(p))
        return pdf_cache[p]

    ranking_provenance = {
        "git_sha": git_sha, "scoring_mode": "weighted", "retrieval_k": None,
        "skill_extractor_mode": ranker.extractor.skill_extractor_mode,
        "pool_policy": "full_pool",
    }
    summary["ranking_provenance"] = ranking_provenance

    eval_reports, csv_rows, baseline_runs = [], [], []
    run_idx = 0
    for cat in MATRIX_JOB_CATEGORIES:
        jc = cat
        for tag in ("near", "far"):
            dc = MATRIX_DISTRACTORS[jc][tag]
            seed = 42 + run_idx
            run_idx += 1
            rng = random.Random(seed)
            jd = _read_jd_from_dir(str(ROOT / "jds"), jc) or _default_jd_for_category(jc)

            t0 = time.time()
            job_paths = _list_pdf_paths(str(ROOT / "datasets/resume_pdfs"), jc)
            dist_paths = _list_pdf_paths(str(ROOT / "datasets/resume_pdfs"), dc)
            rng.shuffle(job_paths)
            rng.shuffle(dist_paths)

            cands = []
            n_j = 0
            for p in job_paths:
                if n_j >= 50:
                    break
                txt = get_pdf(p)
                if len(txt) >= 400:
                    cands.append({"id": f"{jc}::{Path(p).stem}", "text": txt, "true_category": jc})
                    n_j += 1
            n_d = 0
            for p in dist_paths:
                if n_d >= 50:
                    break
                txt = get_pdf(p)
                if len(txt) >= 400:
                    cands.append({"id": f"{dc}::{Path(p).stem}", "text": txt, "true_category": dc})
                    n_d += 1
            rng.shuffle(cands)

            scored = score_pool(ranker, jd, jc, cands)
            dt = time.time() - t0

            top50 = scored[:50]
            tr_metrics = binary_ranking_metrics(
                [s["final_score"] for s in scored],
                [s["true_category"] for s in scored],
                jc, n_j, k_ndcg=10, k_recall=50,
            )
            # Also legacy-mode comparison on EXACT SAME scores
            leg_metrics = binary_ranking_metrics(
                [s["legacy_score"] for s in scored],
                [s["true_category"] for s in scored],
                jc, n_j, k_ndcg=10, k_recall=50,
            )
            coverage_metrics = binary_ranking_metrics(
                [s["coverage_score"] for s in scored],
                [s["true_category"] for s in scored],
                jc, n_j, k_ndcg=10, k_recall=50,
            )
            # Baselines on EXACT SAME candidate pool!
            docs = [c["text"] for c in cands]
            true_cats = [c["true_category"] for c in cands]
            b_uni = binary_ranking_metrics(score_tfidf(docs, jd, (1, 1)), true_cats, jc, n_j)
            b_bi = binary_ranking_metrics(score_tfidf(docs, jd, (1, 2)), true_cats, jc, n_j)
            b_bm25 = binary_ranking_metrics(score_bm25(docs, jd), true_cats, jc, n_j)

            baseline_runs.append({
                "job_category": jc, "distractor_category": dc, "tag": tag,
                "n_job": n_j, "n_dist": n_d,
                "metrics": {
                    "triadrank_weighted": tr_metrics,
                    "triadrank_legacy": leg_metrics,
                    "triadrank_coverage": coverage_metrics,
                    "tfidf_1_2gram": b_bi,
                    "tfidf_unigram": b_uni,
                    "bm25_okapi": b_bm25,
                },
            })

            job_scores_top = [s["final_score"] for s in top50 if s["true_category"] == jc]
            dist_scores_top = [s["final_score"] for s in top50 if s["true_category"] == dc]
            gap = (float(np.mean(job_scores_top)) - float(np.mean(dist_scores_top))) if (job_scores_top and dist_scores_top) else None
            match_rate = float(np.mean([1.0 if s["category"]["match"] else 0.0 for s in top50]))
            t10 = top50[:10]
            t10_j = [s["final_score"] for s in t10 if s["true_category"] == jc]
            t10_d = [s["final_score"] for s in t10 if s["true_category"] == dc]
            t10_gap = (float(np.mean(t10_j)) - float(np.mean(t10_d))) if (t10_j and t10_d) else None
            pw_pairs = len(job_scores_top) * len(dist_scores_top)
            if pw_pairs > 0:
                wins = sum(1.0 if js > ds else (0.5 if js == ds else 0.0) for js in job_scores_top for ds in dist_scores_top)
                pw_acc = round(wins / pw_pairs, 6)
            else:
                pw_acc = None

            # Binary GT NDCG@50
            dcg50 = sum((1.0 if s["true_category"] == jc else 0.0) / math.log2(i + 2) for i, s in enumerate(top50))
            idcg50 = sum(1.0 / math.log2(i + 2) for i in range(min(50, n_j)))
            ndcg50 = dcg50 / idcg50 if idcg50 > 0 else 0.0

            row = {
                "job_category": jc, "distractor_category": dc, "tag": tag, "seed": seed,
                "candidates_total": len(cands), "n_job_used": n_j, "n_distractor_used": n_d,
                "topn": len(top50), "match_rate": round(match_rate, 6),
                "n_job_in_topn": len(job_scores_top), "n_distractor_in_topn": len(dist_scores_top),
                "mean_final_score_job": round(float(np.mean(job_scores_top)), 6) if job_scores_top else "",
                "mean_final_score_distractor": round(float(np.mean(dist_scores_top)), 6) if dist_scores_top else "",
                "mean_final_score_gap": round(gap, 6) if gap is not None else "",
                "top10_job_precision": round(len(t10_j) / len(t10), 6),
                "top10_n_job": len(t10_j), "top10_n_distractor": len(t10_d),
                "top10_mean_score_job": round(float(np.mean(t10_j)), 6) if t10_j else "",
                "top10_mean_score_distractor": round(float(np.mean(t10_d)), 6) if t10_d else "",
                "top10_mean_score_gap": round(t10_gap, 6) if t10_gap is not None else "",
                "pairwise_accuracy": pw_acc if pw_acc is not None else "",
                "pairwise_pairs": pw_pairs,
                "ndcg": round(ndcg50, 6),
                "ndcg_at_10": tr_metrics["ndcg_at_10"],
                "recall_at_50": tr_metrics["recall_at_50"],
                "runtime_seconds": round(dt, 4),
            }
            csv_rows.append(row)
            eval_reports.append({
                "provenance": {
                    **ranking_provenance, "ndcg_definition": "binary_ground_truth_category_match",
                    "candidate_pool_ids": [c["id"] for c in cands],
                },
                "job_category": jc, "distractor_category": dc, "tag": tag,
                "input": {"n_job_used": n_j, "n_distractor_used": n_d, "seed": seed},
                "summary": {"topn": len(top50), "category_match_rate": round(match_rate, 6)},
                "ndcg": {"all": round(ndcg50, 6), "at_10": tr_metrics["ndcg_at_10"]},
                "runtime_seconds": round(dt, 4),
                "results": top50,
            })
            print(
                f"  [{run_idx:02d}/20] {jc:<22} vs {dc:<22} ({tag:<4}) | "
                f"NDCG@10={tr_metrics['ndcg_at_10']:.4f} (leg={leg_metrics['ndcg_at_10']:.4f}, bm25={b_bm25['ndcg_at_10']:.4f}) | "
                f"R@50={tr_metrics['recall_at_50']:.2f} | match={match_rate:.2f} | {dt:.1f}s",
                flush=True,
            )

    # Aggregate baselines + TriadRank
    base_summary = {}
    methods = ["triadrank_weighted", "triadrank_legacy", "triadrank_coverage", "tfidf_1_2gram", "tfidf_unigram", "bm25_okapi"]
    for split_name, pred_fn in [("all", lambda r: True), ("near", lambda r: r["tag"] == "near"), ("far", lambda r: r["tag"] == "far")]:
        sub = [r for r in baseline_runs if pred_fn(r)]
        base_summary[split_name] = {
            m: {
                k: round(float(np.mean([r["metrics"][m][k] for r in sub])), 4)
                for k in ("ndcg_at_10", "p_at_10", "recall_at_50")
            }
            for m in methods
        }

    # Check label distribution & nonzero skill overlap across all 1,000 returned top-50 rows
    all_top50 = [s for rep in eval_reports for s in rep["results"]]
    label_dist = dict(Counter(s["label"] for s in all_top50))
    nonzero_sk = sum(1 for s in all_top50 if s["skill_overlap"] > 0)
    avg_match = float(np.mean([r["match_rate"] for r in csv_rows]))
    avg_rt = float(np.mean([r["runtime_seconds"] for r in csv_rows]))

    # Write evaluation_report.csv & .json
    with open(ROOT / "evaluation_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    (ROOT / "evaluation_report.json").write_text(
        json.dumps({
            "provenance": {**ranking_provenance, "generated_at": datetime.now(timezone.utc).isoformat()},
            "matrix_job_categories": MATRIX_JOB_CATEGORIES,
            "tests_ran": len(eval_reports),
            "avg_match_rate": round(avg_match, 6),
            "rows": csv_rows,
            "reports": eval_reports,
        }, indent=2),
        encoding="utf-8",
    )
    Path(ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/baselines.json").write_text(
        json.dumps({**ranking_provenance, "seed": 42, "n_runs": len(baseline_runs), "summary": base_summary, "runs": baseline_runs}, indent=2),
        encoding="utf-8",
    )

    # Also evaluate strictly UNSEEN test_pdf_ids.txt ranking across all 10 matrix categories!
    print("\n[BONUS] Strictly UNSEEN test_pdf_ids.txt ranking (0% CategoryEncoder overlap)...")
    unseen_pool = []
    for pdf_path in sorted(pdf_root.rglob("*.pdf")):
        if pdf_path.stem not in test_pdf_ids:
            continue
        txt = get_pdf(str(pdf_path))
        if len(txt) >= 300:
            unseen_pool.append({"id": f"{pdf_path.parent.name}::{pdf_path.stem}", "text": txt, "true_category": pdf_path.parent.name})
    unseen_docs = [c["text"] for c in unseen_pool]
    unseen_cats = [c["true_category"] for c in unseen_pool]
    u_runs = []
    for jc in MATRIX_JOB_CATEGORIES:
        n_rel = sum(1 for c in unseen_cats if c == jc)
        if n_rel == 0:
            continue
        jd = _read_jd_from_dir(str(ROOT / "jds"), jc) or _default_jd_for_category(jc)
        scored = score_pool(ranker, jd, jc, unseen_pool)
        ranked_categories = [row["true_category"] for row in scored]
        comparisons = {
            method: binary_ranking_metrics(
                [row[key] for row in scored], ranked_categories, jc, n_rel, k_ndcg=10, k_recall=20,
            )
            for method, key in (
                ("triadrank_weighted", "final_score"),
                ("triadrank_legacy", "legacy_score"),
                ("triadrank_coverage", "coverage_score"),
            )
        }
        u_runs.append({
            "job_category": jc, "n_rel": n_rel, "pool": len(unseen_pool),
            **comparisons,
            "tfidf_1_2gram": binary_ranking_metrics(score_tfidf(unseen_docs, jd, (1, 2)), unseen_cats, jc, n_rel, k_ndcg=10, k_recall=20),
            "tfidf_unigram": binary_ranking_metrics(score_tfidf(unseen_docs, jd, (1, 1)), unseen_cats, jc, n_rel, k_ndcg=10, k_recall=20),
            "bm25_okapi": binary_ranking_metrics(score_bm25(unseen_docs, jd), unseen_cats, jc, n_rel, k_ndcg=10, k_recall=20),
        })
    unseen_summary = {
        m: {
            k: round(float(np.mean([r[m][k] for r in u_runs])), 4)
            for k in ("ndcg_at_10", "p_at_10", "recall_at_20")
        }
        for m in ("triadrank_weighted", "triadrank_legacy", "triadrank_coverage", "tfidf_1_2gram", "tfidf_unigram", "bm25_okapi")
    }
    print("  UNSEEN 249-PDF pool (10 queries, 24-way retrieval):")
    print(" ", json.dumps(unseen_summary, indent=2))
    summary["unseen_249pdf_24way_ranking"] = {"n_pool": len(unseen_pool), "n_queries": len(u_runs), "summary": unseen_summary, "runs": u_runs}

    summary["matrix_20runs"] = {
        "tests_ran": len(eval_reports),
        "avg_match_rate": round(avg_match, 4),
        "avg_runtime_s": round(avg_rt, 2),
        "nonzero_skill_overlap_rows": f"{nonzero_sk}/{len(all_top50)}",
        "label_distribution_top50": label_dist,
        "comparison": base_summary,
    }
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)
    (ROOT / "reports/all_metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== ALL METRICS COMPLETE ===")
    print(json.dumps(summary["matrix_20runs"], indent=2))
    print(f"Total time: {summary['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
