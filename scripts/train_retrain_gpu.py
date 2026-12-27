"""GPU-optimized retraining script for TriadRank ATS (CategoryEncoder + CrossEncoder).

Hardware optimizations for Ada Lovelace / Ampere+ CUDA GPUs (RTX 4050 6GB):
  - Native bfloat16 autocast (no GradScaler overhead, full Tensor Core speed)
  - TF32 matmuls + cudnn.benchmark + float32_matmul_precision("high")
  - Fused AdamW optimizer kernel
  - Pre-tokenized in-RAM storage + dynamic per-batch padding + length bucketing
  - pin_memory + non_blocking H2D transfers
  - Live nvidia-smi telemetry thread (GPU util %, VRAM, power W, temp C)

Trains strictly on zero-leakage splits produced by scripts/prepare_clean_splits.py
and saves checkpoints compatible with pipeline/inference.py (model.save()).

Usage:
    python scripts/train_retrain_gpu.py --model category
    python scripts/train_retrain_gpu.py --model cross
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import types
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy import stats as scipy_stats
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Allow running in CUDA envs without spacy installed (models/__init__.py is lazy)
from models.category_encoder import CategoryEncoder
from models.cross_encoder import MultiHeadCrossEncoder


# ── GPU setup & live nvidia-smi telemetry ───────────────────────────────

def configure_gpu():
    assert torch.cuda.is_available(), "CUDA required for GPU training"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    props = torch.cuda.get_device_properties(0)
    bf16 = torch.cuda.is_bf16_supported()
    print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | bf16: {bf16} | torch: {torch.__version__}")
    return torch.device("cuda"), (torch.bfloat16 if bf16 else torch.float16)


class GPUMonitor:
    """Background nvidia-smi sampler for utilization, VRAM, power, and temp."""

    def __init__(self, interval_s: float = 5.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: list[dict] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3,
                ).strip()
                parts = [p.strip() for p in out.split(",")]
                if len(parts) == 6:
                    s = {
                        "gpu_util": float(parts[0]),
                        "mem_util": float(parts[1]),
                        "vram_used_mb": float(parts[2]),
                        "vram_total_mb": float(parts[3]),
                        "power_w": float(parts[4]),
                        "temp_c": float(parts[5]),
                    }
                    self.samples.append(s)
                    print(
                        f"  [GPU] util={s['gpu_util']:5.1f}% | mem_bw={s['mem_util']:5.1f}% | "
                        f"vram={s['vram_used_mb']:6.0f}/{s['vram_total_mb']:.0f} MiB | "
                        f"pwr={s['power_w']:5.1f}W | temp={s['temp_c']:4.0f}C",
                        flush=True,
                    )
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join(timeout=2)

    def summary(self) -> dict:
        if not self.samples:
            return {}
        return {
            "n_samples": len(self.samples),
            "avg_gpu_util_pct": round(float(np.mean([s["gpu_util"] for s in self.samples])), 1),
            "max_gpu_util_pct": round(float(np.max([s["gpu_util"] for s in self.samples])), 1),
            "avg_vram_mb": round(float(np.mean([s["vram_used_mb"] for s in self.samples])), 0),
            "peak_vram_mb": round(float(np.max([s["vram_used_mb"] for s in self.samples])), 0),
            "avg_power_w": round(float(np.mean([s["power_w"] for s in self.samples])), 1),
            "max_power_w": round(float(np.max([s["power_w"] for s in self.samples])), 1),
            "max_temp_c": round(float(np.max([s["temp_c"] for s in self.samples])), 0),
        }


# ── Helpers: ECE, Temperature scaling, Length-bucketed sampler ──────────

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
    """Fit scalar temperature T minimizing NLL on validation logits."""
    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(targets, dtype=torch.long)

    def nll(temp: float) -> float:
        return float(F.cross_entropy(lt / temp, yt).item())

    res = minimize_scalar(nll, bounds=(0.5, 5.0), method="bounded")
    return float(res.x)


def clean_text(text: str) -> str:
    t = re.sub(r"<[^>]+>", " ", str(text))
    t = re.sub(r"&nbsp;|\\xa0", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class LengthBucketBatchSampler(Sampler):
    """Groups sequences of similar length into batches to minimize padding waste."""

    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool = True, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            # Add jitter so batches vary slightly across epochs while staying length-grouped
            noisy = [(self.lengths[i] + rng.randint(-12, 12), i) for i in indices]
            noisy.sort(key=lambda x: x[0])
            ordered = [i for _, i in noisy]
        else:
            ordered = sorted(indices, key=lambda i: self.lengths[i])

        batches = [ordered[i : i + self.batch_size] for i in range(0, len(ordered), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)


class PreTokenizedCatDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, cat_to_idx: dict[str, int], max_len: int = 256):
        texts = [clean_text(t) for t in df["Resume_str"].astype(str)]
        labels = [cat_to_idx[str(c).strip()] for c in df["Category"]]
        enc = tokenizer(texts, truncation=True, max_length=max_len, padding=False)
        self.input_ids = enc["input_ids"]
        self.labels = labels
        self.lengths = [len(ids) for ids in self.input_ids]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.labels[idx]


def collate_cat(batch, pad_id: int = 0):
    max_len = max(len(ids) for ids, _ in batch)
    # Round up to multiple of 8 for Tensor Core alignment
    max_len = ((max_len + 7) // 8) * 8
    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.empty(bs, dtype=torch.long)
    for i, (ids, y) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :n] = 1
        labels[i] = y
    return input_ids, attn_mask, labels


class PreTokenizedCrossDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 384):
        print(f"  Pre-tokenizing {len(df)} pairs (max_len={max_len})...", flush=True)
        t0 = time.time()
        resumes = [clean_text(t)[:2800] for t in df["resume_text"].astype(str)]
        jds = [clean_text(t)[:1800] for t in df["job_description"].astype(str)]
        self.input_ids = []
        self.token_type_ids = []
        bs = 2000
        for i in range(0, len(df), bs):
            enc = tokenizer(
                resumes[i : i + bs],
                jds[i : i + bs],
                truncation="longest_first",
                max_length=max_len,
                padding=False,
            )
            self.input_ids.extend(enc["input_ids"])
            self.token_type_ids.extend(enc["token_type_ids"])
        self.scores = df["ats_score"].astype(np.float32).to_numpy()
        self.labels = df["label"].astype(np.int64).to_numpy()
        self.lengths = [len(ids) for ids in self.input_ids]
        print(f"  Done in {time.time() - t0:.1f}s (avg len={np.mean(self.lengths):.1f}, max={max(self.lengths)})", flush=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.token_type_ids[idx], self.scores[idx], self.labels[idx]


def collate_cross(batch, pad_id: int = 0):
    max_len = max(len(x[0]) for x in batch)
    max_len = ((max_len + 7) // 8) * 8  # Tensor Core multiple-of-8
    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
    token_type_ids = torch.zeros((bs, max_len), dtype=torch.long)
    scores = torch.empty(bs, dtype=torch.float32)
    labels = torch.empty(bs, dtype=torch.long)
    for i, (ids, tti, sc, y) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :n] = 1
        token_type_ids[i, :n] = torch.tensor(tti, dtype=torch.long)
        scores[i] = float(sc)
        labels[i] = int(y)
    return input_ids, attn_mask, token_type_ids, scores, labels


# ── Train CategoryEncoder ───────────────────────────────────────────────

def train_category(args):
    device, amp_dtype = configure_gpu()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    split_dir = ROOT / "datasets/category_resumes/split_clean"
    tr_df = pd.read_csv(split_dir / "train.csv")
    va_df = pd.read_csv(split_dir / "val.csv")
    te_df = pd.read_csv(split_dir / "test.csv")

    cats = sorted(tr_df["Category"].astype(str).str.strip().unique())
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    id_to_name = {i: c for c, i in cat_to_idx.items()}
    print(f"Category split: train={len(tr_df)}, val={len(va_df)}, test={len(te_df)}, classes={len(cats)}")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", token=False)
    tr_ds = PreTokenizedCatDataset(tr_df, tokenizer, cat_to_idx, max_len=256)
    va_ds = PreTokenizedCatDataset(va_df, tokenizer, cat_to_idx, max_len=256)
    te_ds = PreTokenizedCatDataset(te_df, tokenizer, cat_to_idx, max_len=256)

    bs = args.cat_batch_size
    tr_loader = DataLoader(
        tr_ds,
        batch_sampler=LengthBucketBatchSampler(tr_ds.lengths, bs, shuffle=True, seed=args.seed),
        collate_fn=lambda b: collate_cat(b, tokenizer.pad_token_id),
        pin_memory=True,
    )
    va_loader = DataLoader(
        va_ds, batch_size=128, shuffle=False,
        collate_fn=lambda b: collate_cat(b, tokenizer.pad_token_id), pin_memory=True,
    )
    te_loader = DataLoader(
        te_ds, batch_size=128, shuffle=False,
        collate_fn=lambda b: collate_cat(b, tokenizer.pad_token_id), pin_memory=True,
    )

    model = CategoryEncoder(pretrained_model_name="distilbert-base-uncased", num_classes=len(cats), dropout=0.15).to(device)
    # Mild inverse-sqrt class weighting (prevents small classes from starving while avoiding wild swings)
    counts = np.array([(tr_df["Category"] == c).sum() for c in cats], dtype=np.float32)
    weights = np.sqrt(counts.sum() / (len(cats) * counts))
    weights = weights / weights.mean()
    cw = torch.tensor(weights, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.cat_lr, weight_decay=0.02, fused=True)
    total_steps = len(tr_loader) * args.cat_epochs
    warmup_steps = int(0.10 * total_steps)

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    @torch.no_grad()
    def eval_loader(loader):
        model.eval()
        all_logits, all_y = [], []
        tot_loss, n_b = 0.0, 0
        for ids, mask, y in loader:
            ids, mask, y = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(ids, mask)["logits"]
                loss = F.cross_entropy(logits, y)
            tot_loss += float(loss.item())
            n_b += 1
            all_logits.append(logits.float().cpu().numpy())
            all_y.extend(y.cpu().tolist())
        lg = np.vstack(all_logits)
        yt = np.asarray(all_y)
        pr = torch.softmax(torch.tensor(lg), dim=-1).numpy()
        pd_cls = pr.argmax(axis=1)
        return {
            "loss": tot_loss / max(1, n_b),
            "acc": float(accuracy_score(yt, pd_cls)),
            "f1_macro": float(f1_score(yt, pd_cls, average="macro")),
            "f1_weighted": float(f1_score(yt, pd_cls, average="weighted")),
            "avg_conf": float(pr.max(axis=1).mean()),
            "ece": compute_ece(pr, pd_cls, yt),
            "logits": lg,
            "targets": yt,
        }

    out_dir = ROOT / "checkpoints/category_encoder"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_metrics = {}
    history = []
    no_imp = 0
    patience = 4

    print("\nStarting CategoryEncoder training (bf16 + fused AdamW + dynamic padding)...", flush=True)
    t_start = time.time()
    with GPUMonitor(interval_s=4.0) as mon:
        for epoch in range(1, args.cat_epochs + 1):
            t0 = time.time()
            model.train()
            tr_loss = 0.0
            for ids, mask, y in tr_loader:
                ids, mask, y = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(ids, mask)["logits"]
                    loss = F.cross_entropy(logits, y, weight=cw, label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                tr_loss += float(loss.item())
            tr_loss /= len(tr_loader)
            vm = eval_loader(va_loader)
            dt = time.time() - t0
            print(
                f"Epoch {epoch:02d}/{args.cat_epochs} ({dt:4.1f}s) | tr_loss={tr_loss:.4f} | "
                f"val_loss={vm['loss']:.4f} | acc={vm['acc']:.4f} | f1={vm['f1_macro']:.4f} | "
                f"conf={vm['avg_conf']:.3f} | ece={vm['ece']:.4f}",
                flush=True,
            )
            history.append({
                "epoch": epoch, "train_loss": round(tr_loss, 5),
                "val_loss": round(vm["loss"], 5), "val_acc": round(vm["acc"], 5),
                "val_f1_macro": round(vm["f1_macro"], 5), "val_ece": round(vm["ece"], 5),
            })
            if vm["loss"] < best_loss:
                best_loss = vm["loss"]
                best_metrics = {k: v for k, v in vm.items() if k not in ("logits", "targets")}
                best_metrics["epoch"] = epoch
                no_imp = 0
                model.save(str(out_dir / "best_model.pt"), category_to_idx=cat_to_idx)
            else:
                no_imp += 1
                if no_imp >= patience:
                    print(f"Early stopping at epoch {epoch} (no val_loss gain for {patience} epochs)")
                    break

    total_time = time.time() - t_start
    gpu_stats = mon.summary()

    # Reload best & evaluate strictly on UNSEEN test.csv + fit temperature on val
    best = CategoryEncoder.load(str(out_dir / "best_model.pt"), device=str(device))
    best.eval()
    # swap ref for eval_loader
    model = best
    val_eval = eval_loader(va_loader)
    temp = fit_temperature(val_eval["logits"], val_eval["targets"])
    test_eval = eval_loader(te_loader)

    # Calibrated test metrics
    cal_probs = torch.softmax(torch.tensor(test_eval["logits"]) / temp, dim=-1).numpy()
    cal_preds = cal_probs.argmax(axis=1)
    cal_ece = compute_ece(cal_probs, cal_preds, test_eval["targets"])

    # Unseen Florex IT check (excluding the 150 IDs added to train!)
    excl = set((split_dir / "excluded_florex_ids.txt").read_text(encoding="utf-8").splitlines())
    fl_df = pd.read_csv(ROOT / "datasets/category_resumes/florex_resumes.csv")
    fl_df["ID"] = fl_df["ID"].astype(str)
    dup_ids = set(fl_df["ID"][fl_df["ID"].duplicated(keep=False)])
    fl_unseen = fl_df[(~fl_df["ID"].isin(excl)) & (~fl_df["ID"].isin(dup_ids)) & (fl_df["Category"] == "INFORMATION-TECHNOLOGY")]
    fl_ds = PreTokenizedCatDataset(fl_unseen, tokenizer, cat_to_idx, max_len=256)
    fl_loader = DataLoader(fl_ds, batch_size=128, shuffle=False, collate_fn=lambda b: collate_cat(b, tokenizer.pad_token_id), pin_memory=True)
    fl_eval = eval_loader(fl_loader)
    fl_preds = fl_eval["logits"].argmax(axis=1)
    fl_bd_err = int((fl_preds == cat_to_idx["BUSINESS-DEVELOPMENT"]).sum())

    mapping = {
        "id_to_name": {str(k): v for k, v in id_to_name.items()},
        "name_to_id": cat_to_idx,
    }
    (out_dir / "category_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    summary = {
        "training_date": datetime.now().isoformat(),
        "split": "datasets/category_resumes/split_clean (zero PDF leakage, no Project_manager)",
        "precision": str(amp_dtype),
        "batch_size": bs,
        "lr": args.cat_lr,
        "total_time_s": round(total_time, 1),
        "gpu_telemetry": gpu_stats,
        "best_val_epoch": best_metrics.get("epoch"),
        "best_val_loss": round(best_metrics.get("loss", 0), 5),
        "best_val_metrics": {k: round(v, 5) if isinstance(v, float) else v for k, v in best_metrics.items()},
        "unseen_test_metrics": {
            "n": len(te_df),
            "accuracy": round(test_eval["acc"], 5),
            "f1_macro": round(test_eval["f1_macro"], 5),
            "f1_weighted": round(test_eval["f1_weighted"], 5),
            "loss": round(test_eval["loss"], 5),
            "avg_conf": round(test_eval["avg_conf"], 5),
            "ece_raw": round(test_eval["ece"], 5),
            "temperature": round(temp, 4),
            "ece_calibrated": round(cal_ece, 5),
        },
        "unseen_florex_it": {
            "n": len(fl_unseen),
            "it_accuracy": round(fl_eval["acc"], 5),
            "misclassified_as_bd": fl_bd_err,
            "bd_error_rate_pct": round(100.0 * fl_bd_err / max(1, len(fl_unseen)), 2),
        },
        "training_history": history,
        "model_config": {"pretrained_model": "distilbert-base-uncased", "num_classes": len(cats), "max_seq_length": 256},
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== CATEGORY ENCODER RETRAIN SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "training_history"}, indent=2))


# ── Train CrossEncoder ──────────────────────────────────────────────────

def train_cross(args):
    device, amp_dtype = configure_gpu()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    split_dir = ROOT / "datasets/score dataset/split_clean"
    tr_df = pd.read_csv(split_dir / "train.csv")
    va_df = pd.read_csv(split_dir / "val.csv")
    te_df = pd.read_csv(split_dir / "test.csv")
    if args.max_train_c0 > 0 or args.max_train_c1 > 0:
        parts = []
        c0 = tr_df[tr_df["label"] == 0]
        c1 = tr_df[tr_df["label"] == 1]
        c2 = tr_df[tr_df["label"] == 2]
        if args.max_train_c0 > 0 and len(c0) > args.max_train_c0:
            # Keep balanced mix of real low-score pairs and synthetic cross-cat negatives
            c0_real = c0[c0["is_synthetic_neg"] == 0]
            c0_neg = c0[c0["is_synthetic_neg"] == 1]
            n_real = min(len(c0_real), args.max_train_c0 // 3)
            n_neg = min(len(c0_neg), args.max_train_c0 - n_real)
            c0 = pd.concat([
                c0_real.sample(n=n_real, random_state=args.seed),
                c0_neg.sample(n=n_neg, random_state=args.seed),
            ])
        if args.max_train_c1 > 0 and len(c1) > args.max_train_c1:
            c1 = c1.sample(n=args.max_train_c1, random_state=args.seed)
        tr_df = pd.concat([c0, c1, c2], ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        print(f"Balanced train subset applied: total={len(tr_df)} (all {len(c2)} class-2 kept)")
    print(f"CrossEncoder entity-disjoint split: train={len(tr_df)}, val={len(va_df)}, test={len(te_df)}")
    print(f"  train labels: {tr_df['label'].value_counts().sort_index().to_dict()}")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", token=False)
    tr_ds = PreTokenizedCrossDataset(tr_df, tokenizer, max_len=384)
    va_ds = PreTokenizedCrossDataset(va_df, tokenizer, max_len=384)
    te_ds = PreTokenizedCrossDataset(te_df, tokenizer, max_len=384)

    bs = args.cross_batch_size
    grad_accum = args.cross_grad_accum
    tr_loader = DataLoader(
        tr_ds,
        batch_sampler=LengthBucketBatchSampler(tr_ds.lengths, bs, shuffle=True, seed=args.seed),
        collate_fn=lambda b: collate_cross(b, tokenizer.pad_token_id),
        pin_memory=True,
    )
    va_loader = DataLoader(
        va_ds,
        batch_sampler=LengthBucketBatchSampler(va_ds.lengths, bs * 2, shuffle=False, seed=args.seed),
        collate_fn=lambda b: collate_cross(b, tokenizer.pad_token_id),
        pin_memory=True,
    )
    te_loader = DataLoader(
        te_ds,
        batch_sampler=LengthBucketBatchSampler(te_ds.lengths, bs * 2, shuffle=False, seed=args.seed),
        collate_fn=lambda b: collate_cross(b, tokenizer.pad_token_id),
        pin_memory=True,
    )

    model = MultiHeadCrossEncoder(
        pretrained_model_name="bert-base-uncased",
        num_classes=3,
        dropout=0.1,
    ).to(device)

    # Mild inverse-sqrt class weights ON CUDA (fixes class 2 imbalance cleanly
    # without over-amplifying noisy boundary pairs or crashing on CPU/CUDA mismatch)
    lbl_counts = np.array([(tr_df["label"] == i).sum() for i in range(3)], dtype=np.float32)
    weights = np.sqrt(lbl_counts.sum() / (3.0 * lbl_counts))
    weights = weights / weights.mean()
    cw = torch.tensor(weights, dtype=torch.float32, device=device)
    print(f"Class weights (sqrt inv-freq, on CUDA): {cw.tolist()}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.cross_lr, weight_decay=0.01, fused=True)
    steps_per_epoch = math.ceil(len(tr_loader) / grad_accum)
    total_steps = steps_per_epoch * args.cross_epochs
    warmup_steps = int(0.08 * total_steps)

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    @torch.no_grad()
    def eval_loader(loader):
        model.eval()
        tot_loss, n_b = 0.0, 0
        all_p, all_y, all_s, all_t = [], [], [], []
        for ids, mask, tti, sc, y in loader:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            tti = tti.to(device, non_blocking=True)
            sc = sc.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(ids, mask, token_type_ids=tti)
                reg_loss = F.mse_loss(out["regression_score"], sc)
                cls_loss = F.cross_entropy(out["classification_logits"], y, label_smoothing=0.05)
                loss = 0.5 * reg_loss + 0.5 * cls_loss
            tot_loss += float(loss.item())
            n_b += 1
            all_p.extend(out["classification_logits"].argmax(dim=-1).cpu().tolist())
            all_y.extend(y.cpu().tolist())
            all_s.extend(torch.clamp(out["regression_score"].float(), 0.0, 1.0).cpu().tolist())
            all_t.extend(sc.float().cpu().tolist())
        return {
            "val_loss": tot_loss / max(1, n_b),
            "accuracy": float(accuracy_score(all_y, all_p)),
            "mse": float(mean_squared_error(all_t, all_s)),
            "mae": float(mean_absolute_error(all_t, all_s)),
            "f1_macro": float(f1_score(all_y, all_p, average="macro")),
            "f1_weighted": float(f1_score(all_y, all_p, average="weighted")),
            "pred_counts": {str(k): int(v) for k, v in sorted(Counter(all_p).items())},
        }

    out_dir = ROOT / "checkpoints/cross_encoder"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_metrics = {}
    history = []
    no_imp = 0
    patience = 2

    print(
        f"\nStarting CrossEncoder training (bf16 + TF32 + fused AdamW + dynamic padding, "
        f"bs={bs}x{grad_accum}={bs*grad_accum}, epochs={args.cross_epochs})...",
        flush=True,
    )
    t_start = time.time()
    with GPUMonitor(interval_s=20.0) as mon:
        for epoch in range(1, args.cross_epochs + 1):
            t0 = time.time()
            model.train()
            tr_loss, tr_reg, tr_cls = 0.0, 0.0, 0.0
            optimizer.zero_grad(set_to_none=True)
            for bi, (ids, mask, tti, sc, y) in enumerate(tr_loader):
                ids = ids.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tti = tti.to(device, non_blocking=True)
                sc = sc.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(ids, mask, token_type_ids=tti)
                    reg_loss = F.mse_loss(out["regression_score"], sc)
                    cls_loss = F.cross_entropy(
                        out["classification_logits"], y, weight=cw, label_smoothing=0.05
                    )
                    loss = (0.5 * reg_loss + 0.5 * cls_loss) / grad_accum
                loss.backward()
                tr_loss += float((loss.item()) * grad_accum)
                tr_reg += float(reg_loss.item())
                tr_cls += float(cls_loss.item())
                if (bi + 1) % grad_accum == 0 or (bi + 1) == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (bi + 1) % 600 == 0:
                    print(
                        f"    ep {epoch} step {bi+1}/{len(tr_loader)} "
                        f"({(bi+1)/(time.time()-t0):.1f} batch/s) loss={tr_loss/(bi+1):.4f}",
                        flush=True,
                    )

            n_tr = len(tr_loader)
            vm = eval_loader(va_loader)
            dt = time.time() - t0
            print(
                f"Epoch {epoch:02d}/{args.cross_epochs} ({dt:5.1f}s) | tr_loss={tr_loss/n_tr:.4f} "
                f"(reg={tr_reg/n_tr:.4f}, cls={tr_cls/n_tr:.4f}) | "
                f"val_loss={vm['val_loss']:.4f} | acc={vm['accuracy']:.4f} | "
                f"mse={vm['mse']:.5f} | f1={vm['f1_macro']:.4f} | preds={vm['pred_counts']}",
                flush=True,
            )
            history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss / n_tr, 5),
                "val_loss": round(vm["val_loss"], 5),
                "val_accuracy": round(vm["accuracy"], 5),
                "val_mse": round(vm["mse"], 6),
                "val_mae": round(vm["mae"], 6),
                "val_f1_macro": round(vm["f1_macro"], 5),
                "pred_counts": vm["pred_counts"],
            })
            if vm["val_loss"] < best_loss:
                best_loss = vm["val_loss"]
                best_metrics = dict(vm)
                best_metrics["epoch"] = epoch
                no_imp = 0
                model.save(str(out_dir / "best_model.pt"))
            else:
                no_imp += 1
                if no_imp >= patience:
                    print(f"Early stopping at epoch {epoch} (no val_loss gain for {patience} epochs)")
                    break

    total_time = time.time() - t_start
    gpu_stats = mon.summary()

    # Reload best & evaluate strictly on entity-disjoint TEST + Florex OOD!
    best = MultiHeadCrossEncoder.load(str(out_dir / "best_model.pt"), device=str(device))
    best.eval()
    model = best
    test_metrics = eval_loader(te_loader)

    # Florex OOD check (with token_type_ids=True!)
    fl_df = pd.read_csv(ROOT / "datasets/category_resumes/florex_resumes.csv")
    it_texts = fl_df[fl_df["Category"] == "INFORMATION-TECHNOLOGY"]["Resume_str"].astype(str).tolist()[:400]
    jds = {
        "IT": "Senior Software Engineer — build scalable distributed systems. Python, Java, or Go. Cloud-native (AWS/GCP), containers (Docker/Kubernetes), CI/CD. Strong CS fundamentals and system design.",
        "BD": "Project Manager — lead cross-functional initiatives, manage timelines, budgets, stakeholder communication. PMP certification preferred. Agile/Scrum experience.",
        "CHEF": "Executive Chef — menu planning, kitchen brigade leadership, culinary inventory, food safety compliance, fine dining plating.",
        "ACC": "Senior Accountant — GAAP, general ledger, month-end close, reconciliations, financial reporting, QuickBooks, Excel, audit support. CPA preferred.",
    }
    fl_res = {}
    scores_map = {}
    for k, jd in jds.items():
        sc_all, lb_all = [], []
        for i in range(0, len(it_texts), 64):
            batch = it_texts[i : i + 64]
            enc = tokenizer(batch, [jd] * len(batch), truncation="longest_first", max_length=384, padding=True, return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                pred = model.predict(
                    enc["input_ids"].to(device),
                    enc["attention_mask"].to(device),
                    token_type_ids=enc["token_type_ids"].to(device),
                )
            sc_all.extend(pred["score"].float().cpu().tolist())
            lb_all.extend(pred["predicted_class"].cpu().tolist())
        arr = np.asarray(sc_all)
        scores_map[k] = arr
        fl_res[f"IT_x_{k}"] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "labels": {str(c): int(v) for c, v in sorted(Counter(lb_all).items())},
        }
    for comp in ("BD", "CHEF", "ACC"):
        a, b = scores_map["IT"], scores_map[comp]
        t_stat, p_val = scipy_stats.ttest_ind(a, b)
        ps = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        fl_res[f"IT_vs_{comp}"] = {
            "t": round(float(t_stat), 3),
            "p": float(p_val),
            "pooled_d": round(float((a.mean() - b.mean()) / max(ps, 1e-12)), 4),
        }

    summary = {
        "training_date": datetime.now().isoformat(),
        "split": "datasets/score dataset/split_clean (0 resume overlap, 0 JD overlap across splits)",
        "precision": str(amp_dtype),
        "batch_size": bs,
        "grad_accum": grad_accum,
        "effective_batch_size": bs * grad_accum,
        "lr": args.cross_lr,
        "class_weights_sqrt": [round(float(x), 4) for x in cw.tolist()],
        "total_time_s": round(total_time, 1),
        "gpu_telemetry": gpu_stats,
        "best_val_epoch": best_metrics.get("epoch"),
        "best_val_loss": round(best_metrics.get("val_loss", 0), 5),
        "best_val_metrics": {k: round(v, 5) if isinstance(v, float) else v for k, v in best_metrics.items()},
        "entity_disjoint_test_metrics": {k: round(v, 5) if isinstance(v, float) else v for k, v in test_metrics.items()},
        "florex_ood_with_token_type_ids": fl_res,
        "training_history": history,
        "model_config": {"pretrained_model": "bert-base-uncased", "num_classes": 3, "max_seq_length": 384},
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== CROSS-ENCODER RETRAIN SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "training_history"}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["category", "cross", "both"], required=True)
    ap.add_argument("--cat_epochs", type=int, default=12)
    ap.add_argument("--cat_batch_size", type=int, default=64)
    ap.add_argument("--cat_lr", type=float, default=3e-5)
    ap.add_argument("--cross_epochs", type=int, default=4)
    ap.add_argument("--cross_batch_size", type=int, default=24)
    ap.add_argument("--cross_grad_accum", type=int, default=3)
    ap.add_argument("--cross_lr", type=float, default=2.5e-5)
    ap.add_argument("--max_train_c0", type=int, default=0)
    ap.add_argument("--max_train_c1", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.model in ("category", "both"):
        train_category(args)
    if args.model in ("cross", "both"):
        train_cross(args)


if __name__ == "__main__":
    main()
