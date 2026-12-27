"""Reproducible lexical baseline evaluator (BM25Okapi + TF-IDF) for TriadRank.

Evaluates TF-IDF (unigram), TF-IDF (1-2 gram), and BM25Okapi (k1=1.5, b=0.75)
using binary ground-truth category relevance across the exact 10-category ×
{near, far} matrix defined in ``scripts/eval_rank_pdfs.py``.

No third-party BM25 dependency is required (pure-Python BM25Okapi).

Usage:
    python scripts/eval_baselines.py --pdf_dir datasets/resume_pdfs --output reports/baselines.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.loaders import clean_resume_text, validate_category
from data.pdf_processing import PDFProcessingConfig, PDFTextExtractor
from scripts.eval_rank_pdfs import (
    MATRIX_DISTRACTORS,
    MATRIX_JOB_CATEGORIES,
    _default_jd_for_category,
    _list_pdf_paths,
    _read_jd_from_dir,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Okapi:
    """Minimal, deterministic BM25Okapi ranker (Robertson et al.)."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: List[Counter] = [Counter(doc) for doc in corpus]
        self.doc_lens = np.array([len(doc) for doc in corpus], dtype=float)
        self.avgdl = float(self.doc_lens.mean()) if len(corpus) else 0.0
        self.n_docs = len(corpus)

        df = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=float)
        if self.n_docs == 0 or self.avgdl == 0.0:
            return scores
        for term in query:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, counts in enumerate(self.doc_freqs):
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_lens[idx] / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


def binary_ranking_metrics(
    scores: Sequence[float],
    true_categories: Sequence[str],
    target_category: str,
    n_relevant_total: int,
    k_ndcg: int = 10,
    k_recall: int = 50,
) -> Dict[str, float]:
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    target = validate_category(target_category)
    rels = [1.0 if validate_category(true_categories[i]) == target else 0.0 for i in order]

    top_k = rels[:k_ndcg]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(top_k))
    ideal = min(k_ndcg, n_relevant_total)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal))
    ndcg_at_k = dcg / idcg if idcg > 0 else 0.0

    p_at_k = sum(top_k) / float(len(top_k)) if top_k else 0.0
    r_at_50 = sum(rels[:k_recall]) / float(n_relevant_total) if n_relevant_total > 0 else 0.0
    return {
        f"ndcg_at_{k_ndcg}": round(float(ndcg_at_k), 6),
        f"p_at_{k_ndcg}": round(float(p_at_k), 6),
        f"recall_at_{k_recall}": round(float(r_at_50), 6),
    }


def score_tfidf(docs: Sequence[str], jd: str, ngram_range=(1, 1)) -> np.ndarray:
    vec = TfidfVectorizer(stop_words="english", ngram_range=ngram_range, sublinear_tf=True)
    mat = vec.fit_transform(list(docs) + [jd])
    return cosine_similarity(mat[:-1], mat[-1:]).ravel()


def score_bm25(docs: Sequence[str], jd: str) -> np.ndarray:
    bm25 = BM25Okapi([tokenize(d) for d in docs])
    return bm25.get_scores(tokenize(jd))


def evaluate_matrix(
    pdf_dir: str,
    jd_dir: str = "",
    n_job: int = 50,
    n_distractor: int = 50,
    min_chars: int = 400,
    seed: int = 42,
) -> Dict:
    pdf_extractor = PDFTextExtractor(PDFProcessingConfig(cache_enabled=True))
    methods = {
        "tfidf_unigram": lambda d, j: score_tfidf(d, j, (1, 1)),
        "tfidf_1_2gram": lambda d, j: score_tfidf(d, j, (1, 2)),
        "bm25_okapi": score_bm25,
    }

    runs = []
    idx = 0
    for cat in MATRIX_JOB_CATEGORIES:
        jc = validate_category(cat)
        dist_map = MATRIX_DISTRACTORS.get(jc, {})
        for tag in ("near", "far"):
            dc = validate_category(dist_map[tag])
            rng = random.Random(seed + idx)
            idx += 1

            jd = _read_jd_from_dir(jd_dir, jc) or _default_jd_for_category(jc)
            job_paths = _list_pdf_paths(pdf_dir, jc)
            dist_paths = _list_pdf_paths(pdf_dir, dc)
            rng.shuffle(job_paths)
            rng.shuffle(dist_paths)

            docs, cats = [], []
            n_j = 0
            for p in job_paths:
                if n_j >= n_job:
                    break
                t = clean_resume_text(pdf_extractor.extract(p))
                if len(t) >= min_chars:
                    docs.append(t)
                    cats.append(jc)
                    n_j += 1
            n_d = 0
            for p in dist_paths:
                if n_d >= n_distractor:
                    break
                t = clean_resume_text(pdf_extractor.extract(p))
                if len(t) >= min_chars:
                    docs.append(t)
                    cats.append(dc)
                    n_d += 1

            run_metrics = {}
            for name, fn in methods.items():
                sc = fn(docs, jd)
                run_metrics[name] = binary_ranking_metrics(sc, cats, jc, n_j)
            runs.append({"job_category": jc, "distractor_category": dc, "tag": tag, "n_job": n_j, "n_dist": n_d, "metrics": run_metrics})

    summary = {}
    for split_name, filt in [("all", lambda r: True), ("near", lambda r: r["tag"] == "near"), ("far", lambda r: r["tag"] == "far")]:
        subset = [r for r in runs if filt(r)]
        summary[split_name] = {
            m: {
                k: round(float(np.mean([r["metrics"][m][k] for r in subset])), 4)
                for k in ("ndcg_at_10", "p_at_10", "recall_at_50")
            }
            for m in methods
        }

    return {"seed": seed, "n_runs": len(runs), "summary": summary, "runs": runs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf_dir", default="datasets/resume_pdfs")
    ap.add_argument("--jd_dir", default="jds")
    ap.add_argument("--n_job", type=int, default=50)
    ap.add_argument("--n_distractor", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="reports/baselines.json")
    args = ap.parse_args()

    res = evaluate_matrix(
        pdf_dir=args.pdf_dir,
        jd_dir=args.jd_dir,
        n_job=args.n_job,
        n_distractor=args.n_distractor,
        seed=args.seed,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote baseline report to {out}")
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
