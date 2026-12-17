"""
ecg5000_benchmark.py
--------------------
Frozen, leak-free ECG5000 benchmark comparing 5 models:
  1. Logistic Regression (balanced class weights)
  2. Small 1D-CNN (class-weighted cross-entropy)
  3. Plain LNN (hidden_dim=32, dt=0.1, frozen lnn.py)
  4. GA-tuned LNN (GA re-run inside each seed on train/val only)
  5. Stage 4 Full Pipeline: GA-tuned LNN + KAN-NeuralODE + Reservoir readout
     (GA re-run inside each seed on train/val only, frozen hybrids.py/reservoir.py)

Protocol:
  - Pools official ECG5000 files and removes exact duplicate feature vectors -> 5,000 unique
    univariate series (length 140, 5 classes).
  - Creates a fresh stratified 60/20/20 train/val/test split per seed (3000/1000/1000).
    NOTE: Results are NOT directly comparable to papers using the official 500/4500 split.
  - Fits z-score standardization on TRAIN ONLY for each seed.
  - Uses identical inverse-frequency class-weighted cross-entropy loss across all models.
  - Primary metric: macro F1. Also logs balanced accuracy, accuracy, per-class recall,
    and full 5x5 confusion matrices.
  - Uses val macro F1 (tie-broken by lowest val loss) for GA fitness, checkpointing,
    and early stopping (patience=8, epoch cap=35).
  - Scores test ONCE per trained model after training finishes.

Usage:
  python ecg5000_benchmark.py --seeds 0          # Time 1 seed first
  python ecg5000_benchmark.py --seeds 0 1 2 3 4  # Full 5-seed run
"""

import argparse
import copy
import json
import os
import random
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from ga_optimize import SEARCH_SPACE
from hybrids import BestPipeline, Hybrid2_LNN_KAN_NODE
from lnn import LNNClassifier

# ---- Frozen benchmark configuration ----
N_CLASSES = 5
EPOCHS = 35
PATIENCE = 8
BATCH_SIZE = 64
LR = 1e-3
PLAIN_HIDDEN_DIM = 32
PLAIN_LNN_DT = 0.1
RESERVOIR_DIM = 256

# Identical GA budget for both LNN-GA and Hybrid-GA (re-run inside each seed)
GA_POP_SIZE = 6
GA_GENERATIONS = 4
GA_EVAL_EPOCHS = 5
GA_WORKERS = 6
TORCH_THREADS_GA_WORKER = 2
TORCH_THREADS_TRAIN = 4

DATA_TRAIN_PATH = "datasets/ECG5000/ECG5000_TRAIN.raw"
DATA_TEST_PATH = "datasets/ECG5000/ECG5000_TEST.raw"
DATA_TRAIN_URL = (
    "https://raw.githubusercontent.com/tejaslodaya/timeseries-clustering-vae/"
    "master/data/ECG5000/ECG5000_TRAIN"
)
DATA_TEST_URL = (
    "https://raw.githubusercontent.com/tejaslodaya/timeseries-clustering-vae/"
    "master/data/ECG5000/ECG5000_TEST"
)


class Small1DCNN(nn.Module):
    """Compact 1D-CNN baseline for univariate time-series classification."""

    def __init__(self, in_dim=1, n_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(64, n_classes)

    def forward(self, x):
        # x: (batch, seq_len, in_dim) -> (batch, in_dim, seq_len)
        x = x.transpose(1, 2)
        feat = self.net(x).squeeze(-1)
        return self.head(feat)


def ensure_ecg5000_downloaded():
    """Downloads ECG5000 raw files if missing so the script runs on a fresh clone."""
    os.makedirs(os.path.dirname(DATA_TRAIN_PATH), exist_ok=True)
    for path, url in [(DATA_TRAIN_PATH, DATA_TRAIN_URL), (DATA_TEST_PATH, DATA_TEST_URL)]:
        if not os.path.exists(path):
            print(f"Downloading {url} -> {path} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(path, "wb") as f:
                f.write(resp.read())


def load_pooled_ecg5000():
    """Pools official ECG5000 files and removes exact duplicate feature rows."""
    ensure_ecg5000_downloaded()
    tr = np.loadtxt(DATA_TRAIN_PATH, delimiter=",")
    te = np.loadtxt(DATA_TEST_PATH, delimiter=",")
    pooled = np.vstack([tr, te])
    y_raw = pooled[:, 0].astype(np.int64)
    X_raw = pooled[:, 1:].astype(np.float32)

    # Deduplicate exact feature vectors (preserving first occurrence order)
    _, uniq_idx = np.unique(X_raw, axis=0, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    X = X_raw[uniq_idx]
    y = y_raw[uniq_idx] - 1  # map classes 1..5 -> 0..4

    info = {
        "pooled_rows": int(len(X_raw)),
        "duplicates_removed": int(len(X_raw) - len(X)),
        "unique_rows": int(len(X)),
        "seq_len": int(X.shape[1]),
        "class_counts": {int(c): int(cnt) for c, cnt in zip(*np.unique(y, return_counts=True))},
    }
    return X, y, info


def make_seed_split(X, y, seed):
    """Stratified 60/20/20 train/val/test split for a given seed, with z-score
    normalization fit strictly on TRAIN ONLY."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp
    )

    # Confirm zero exact overlap between train/val and test
    tv_bytes = set(r.tobytes() for r in np.vstack([X_train, X_val]))
    overlap = sum(1 for r in X_test if r.tobytes() in tv_bytes)
    assert overlap == 0, f"Overlap detected on seed {seed}: {overlap}"

    # Fit normalization on TRAIN ONLY
    mean = float(X_train.mean())
    std = float(X_train.std()) + 1e-8
    X_train = ((X_train - mean) / std)[:, :, None]  # (N, T, 1)
    X_val = ((X_val - mean) / std)[:, :, None]
    X_test = ((X_test - mean) / std)[:, :, None]

    # Inverse-frequency class weights from TRAIN ONLY (matches sklearn 'balanced')
    counts = np.bincount(y_train, minlength=N_CLASSES)
    class_weights = (len(y_train) / (N_CLASSES * counts)).astype(np.float32)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_weights


def make_loader(X, y, shuffle=False):
    ds = torch.utils.data.TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


@torch.no_grad()
def evaluate_pytorch(model, loader, criterion, device="cpu"):
    model.eval()
    all_preds, all_labels = [], []
    total_loss, total = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        total_loss += criterion(out, yb).item() * yb.size(0)
        preds = out.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(yb.cpu().numpy())
        total += yb.size(0)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    val_loss = total_loss / total
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    acc = accuracy_score(all_labels, all_preds)
    recalls = recall_score(
        all_labels, all_preds, average=None, labels=list(range(N_CLASSES)), zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(N_CLASSES)))
    return {
        "loss": float(val_loss),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(bal_acc),
        "accuracy": float(acc),
        "per_class_recall": [float(r) for r in recalls],
        "confusion_matrix": cm.tolist(),
    }


def train_pytorch_model(
    model, train_loader, val_loader, class_weights, epochs=EPOCHS, patience=PATIENCE, lr=LR
):
    """Trains with class-weighted CrossEntropyLoss, selecting checkpoint and
    early-stopping strictly on val macro F1 (ties broken by lowest val loss)."""
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_f1 = -1.0
    best_loss = float("inf")
    best_state = None
    no_improve = 0
    epochs_ran = 0
    epoch_history = []

    for epoch in range(epochs):
        epochs_ran = epoch + 1
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * yb.size(0)
            tr_n += yb.size(0)

        train_loss = tr_loss_sum / tr_n
        val_m = evaluate_pytorch(model, val_loader, criterion)
        epoch_history.append(
            {
                "epoch": epochs_ran,
                "train_loss": round(float(train_loss), 6),
                "val_loss": round(float(val_m["loss"]), 6),
                "val_macro_f1": round(float(val_m["macro_f1"]) * 100, 4),
            }
        )
        improved = (val_m["macro_f1"] > best_f1) or (
            val_m["macro_f1"] == best_f1 and val_m["loss"] < best_loss
        )
        if improved:
            best_f1 = val_m["macro_f1"]
            best_loss = val_m["loss"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience is not None and no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1, best_loss, epochs_ran, epoch_history


def _ga_eval_worker(args):
    """Evaluates one GA individual on train/val ONLY."""
    kind, ind, eval_seed, X_train, y_train, X_val, y_val, class_weights = args
    torch.set_num_threads(TORCH_THREADS_GA_WORKER)
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    torch.manual_seed(eval_seed)

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)

    if kind == "lnn":
        model = LNNClassifier(
            in_dim=1, hidden_dim=ind["hidden_dim"], n_classes=N_CLASSES, dt=ind["lnn_dt"]
        )
    elif kind == "hybrid":
        model = Hybrid2_LNN_KAN_NODE(
            in_dim=1,
            hidden_dim=ind["hidden_dim"],
            n_classes=N_CLASSES,
            grid_size=ind["grid_size"],
            solver=ind["solver"],
            lnn_dt=ind["lnn_dt"],
        )
    else:
        raise ValueError(kind)

    _, val_f1, val_loss, _, _ = train_pytorch_model(
        model,
        train_loader,
        val_loader,
        class_weights,
        epochs=GA_EVAL_EPOCHS,
        patience=None,
    )
    return (val_f1, -val_loss)


def run_ga_search(kind, seed, X_train, y_train, X_val, y_val, class_weights):
    """Runs GA inside a given seed using ONLY that seed's train/val split.
    Fitness = (val_macro_f1, -val_loss)."""
    space = (
        {"hidden_dim": SEARCH_SPACE["hidden_dim"], "lnn_dt": SEARCH_SPACE["lnn_dt"]}
        if kind == "lnn"
        else SEARCH_SPACE
    )
    rng = random.Random(1000 + seed * 17 + (0 if kind == "lnn" else 1))

    def rand_ind():
        return {g: rng.choice(vals) for g, vals in space.items()}

    def xover(a, b):
        return {g: (a[g] if rng.random() < 0.5 else b[g]) for g in space}

    def mut(ind, p=0.25):
        out = copy.deepcopy(ind)
        for g, vals in space.items():
            if rng.random() < p:
                out[g] = rng.choice(vals)
        return out

    def tourney(pop, fits, k=3):
        idxs = rng.sample(range(len(pop)), k)
        return pop[max(idxs, key=lambda i: fits[i])]

    population = [rand_ind() for _ in range(GA_POP_SIZE)]
    best_ind, best_fit = None, (-1.0, -float("inf"))
    history = []

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=GA_WORKERS) as ex:
        for gen in range(GA_GENERATIONS):
            jobs = [
                (
                    kind,
                    ind,
                    seed * 1000 + gen * 100 + idx,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    class_weights,
                )
                for idx, ind in enumerate(population)
            ]
            fits = list(ex.map(_ga_eval_worker, jobs))
            gen_best_idx = max(range(len(population)), key=lambda i: fits[i])
            if fits[gen_best_idx] > best_fit:
                best_fit = fits[gen_best_idx]
                best_ind = copy.deepcopy(population[gen_best_idx])
            history.append(round(best_fit[0], 4))
            print(
                f"    [{kind.upper()}-GA seed={seed}] gen {gen+1}/{GA_GENERATIONS}: "
                f"best_val_f1={best_fit[0]:.4f} (loss={-best_fit[1]:.4f}) cfg={best_ind}",
                flush=True,
            )

            new_pop = [copy.deepcopy(population[gen_best_idx])]
            while len(new_pop) < GA_POP_SIZE:
                p1 = tourney(population, fits)
                p2 = tourney(population, fits)
                new_pop.append(mut(xover(p1, p2)))
            population = new_pop

    elapsed = time.time() - t0
    return best_ind, best_fit[0], elapsed, history


def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers())
    return trainable, total


def run_one_seed(seed, X, y):
    t_seed_start = time.time()
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_weights = make_seed_split(
        X, y, seed
    )
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    rows = []
    epoch_logs = []
    ga_records = []
    test_class_counts = np.bincount(y_test, minlength=N_CLASSES).tolist()

    print(
        f"\n================ SEED {seed} (train={len(y_train)}, val={len(y_val)}, test={len(y_test)}, "
        f"test_class_counts={test_class_counts}) ================",
        flush=True,
    )

    # 1. Baseline: Logistic Regression (balanced class weights)
    t0 = time.time()
    lr_clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    lr_clf.fit(X_train.squeeze(-1), y_train)
    train_t = time.time() - t0
    val_preds = lr_clf.predict(X_val.squeeze(-1))
    val_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
    test_preds = lr_clf.predict(X_test.squeeze(-1))
    lr_params = int(lr_clf.coef_.size + lr_clf.intercept_.size)
    lr_recalls = recall_score(
        y_test, test_preds, average=None, labels=list(range(N_CLASSES)), zero_division=0
    )
    lr_cm = confusion_matrix(y_test, test_preds, labels=list(range(N_CLASSES)))
    rows.append(
        {
            "model_key": "logreg",
            "model": "Baseline 1: Logistic Regression",
            "seed": seed,
            "test_macro_f1": round(f1_score(y_test, test_preds, average="macro", zero_division=0) * 100, 4),
            "test_balanced_acc": round(balanced_accuracy_score(y_test, test_preds) * 100, 4),
            "test_accuracy": round(accuracy_score(y_test, test_preds) * 100, 4),
            "val_macro_f1": round(val_f1 * 100, 4),
            "per_class_recall": [round(float(r) * 100, 2) for r in lr_recalls],
            "confusion_matrix": lr_cm.tolist(),
            "trainable_params": lr_params,
            "total_params": lr_params,
            "epochs_ran": int(lr_clf.n_iter_.max()),
            "train_time_sec": round(train_t, 2),
            "ga_time_sec": 0.0,
            "config": "class_weight=balanced, C=1.0",
        }
    )
    print(
        f"  [Seed {seed}] Logistic Regression | F1={rows[-1]['test_macro_f1']:.2f}% | "
        f"BalAcc={rows[-1]['test_balanced_acc']:.2f}% | Acc={rows[-1]['test_accuracy']:.2f}% | "
        f"train={train_t:.2f}s",
        flush=True,
    )

    # Helper for PyTorch models
    def eval_torch_stage(model_key, model_name, model, ga_time, cfg_str):
        torch.set_num_threads(TORCH_THREADS_TRAIN)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        train_loader = make_loader(X_train, y_train, shuffle=True)
        val_loader = make_loader(X_val, y_val, shuffle=False)
        test_loader = make_loader(X_test, y_test, shuffle=False)

        trainable_p, total_p = count_params(model)
        t_tr = time.time()
        model, best_val_f1, _, ep_ran, ep_hist = train_pytorch_model(
            model, train_loader, val_loader, class_weights, epochs=EPOCHS, patience=PATIENCE
        )
        tr_time = time.time() - t_tr
        for eh in ep_hist:
            epoch_logs.append({"seed": seed, "model_key": model_key, "model": model_name, **eh})
        test_m = evaluate_pytorch(model, test_loader, criterion)
        row = {
            "model_key": model_key,
            "model": model_name,
            "seed": seed,
            "test_macro_f1": round(test_m["macro_f1"] * 100, 4),
            "test_balanced_acc": round(test_m["balanced_accuracy"] * 100, 4),
            "test_accuracy": round(test_m["accuracy"] * 100, 4),
            "val_macro_f1": round(best_val_f1 * 100, 4),
            "per_class_recall": [round(r * 100, 2) for r in test_m["per_class_recall"]],
            "confusion_matrix": test_m["confusion_matrix"],
            "trainable_params": trainable_p,
            "total_params": total_p,
            "epochs_ran": ep_ran,
            "train_time_sec": round(tr_time, 2),
            "ga_time_sec": round(ga_time, 2),
            "config": cfg_str,
        }
        print(
            f"  [Seed {seed}] {model_name:34s} | F1={row['test_macro_f1']:.2f}% | "
            f"BalAcc={row['test_balanced_acc']:.2f}% | Acc={row['test_accuracy']:.2f}% | "
            f"ep={ep_ran} | train={tr_time:.1f}s | ga={ga_time:.1f}s",
            flush=True,
        )
        return row

    # 2. Baseline: Small 1D-CNN
    torch.manual_seed(seed)
    rows.append(
        eval_torch_stage(
            "cnn1d", "Baseline 2: Small 1D-CNN", Small1DCNN(1, N_CLASSES), 0.0, "32->64 conv"
        )
    )

    # 3. Plain LNN
    torch.manual_seed(seed)
    rows.append(
        eval_torch_stage(
            "plain_lnn",
            "Plain LNN",
            LNNClassifier(1, PLAIN_HIDDEN_DIM, N_CLASSES, dt=PLAIN_LNN_DT),
            0.0,
            f"hidden_dim={PLAIN_HIDDEN_DIM}, dt={PLAIN_LNN_DT}",
        )
    )

    # 4. GA-tuned LNN (GA re-run inside this seed on train/val ONLY)
    lnn_cfg, lnn_ga_val_f1, lnn_ga_time, _ = run_ga_search(
        "lnn", seed, X_train, y_train, X_val, y_val, class_weights
    )
    ga_records.append(
        {
            "seed": seed,
            "ga_type": "LNN-GA",
            "best_val_macro_f1": round(lnn_ga_val_f1 * 100, 4),
            "ga_time_sec": round(lnn_ga_time, 2),
            "best_config": json.dumps(lnn_cfg),
        }
    )
    torch.manual_seed(seed)
    rows.append(
        eval_torch_stage(
            "ga_lnn",
            "GA-tuned LNN",
            LNNClassifier(1, lnn_cfg["hidden_dim"], N_CLASSES, dt=lnn_cfg["lnn_dt"]),
            lnn_ga_time,
            json.dumps(lnn_cfg),
        )
    )

    # 5. Stage 4 Full Pipeline (Hybrid GA re-run inside this seed on train/val ONLY)
    hyb_cfg, hyb_ga_val_f1, hyb_ga_time, _ = run_ga_search(
        "hybrid", seed, X_train, y_train, X_val, y_val, class_weights
    )
    ga_records.append(
        {
            "seed": seed,
            "ga_type": "Hybrid-GA",
            "best_val_macro_f1": round(hyb_ga_val_f1 * 100, 4),
            "ga_time_sec": round(hyb_ga_time, 2),
            "best_config": json.dumps(hyb_cfg),
        }
    )
    torch.manual_seed(seed)
    rows.append(
        eval_torch_stage(
            "stage4_full",
            "Stage 4: Full Pipeline",
            BestPipeline(
                in_dim=1,
                hidden_dim=hyb_cfg["hidden_dim"],
                n_classes=N_CLASSES,
                grid_size=hyb_cfg["grid_size"],
                solver=hyb_cfg["solver"],
                lnn_dt=hyb_cfg["lnn_dt"],
                reservoir_dim=RESERVOIR_DIM,
            ),
            hyb_ga_time,
            json.dumps(hyb_cfg),
        )
    )

    seed_wall = time.time() - t_seed_start
    print(f"  --> Seed {seed} total wall time: {seed_wall:.1f}s ({seed_wall/60:.2f} min)", flush=True)
    return rows, seed_wall, epoch_logs, ga_records, test_class_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--merge-seed0", type=str, default="")
    args = parser.parse_args()

    X, y, info = load_pooled_ecg5000()
    print("=== ECG5000 Dataset Summary ===", flush=True)
    print(json.dumps(info, indent=2), flush=True)
    print(
        f"Config: epochs={EPOCHS}, patience={PATIENCE}, batch_size={BATCH_SIZE}, "
        f"GA=(pop={GA_POP_SIZE}, gen={GA_GENERATIONS}, eval_ep={GA_EVAL_EPOCHS})",
        flush=True,
    )

    all_rows = []
    seed_times = []
    all_epoch_logs = []
    all_ga_records = []
    test_counts_by_seed = {}

    if args.merge_seed0:
        # Compute seed 0 test class counts without touching model training
        _, _, (_, y_test0), _ = make_seed_split(X, y, 0)
        test_counts_by_seed[0] = np.bincount(y_test0, minlength=N_CLASSES).tolist()
        # Record seed 0 GA summary from the already-completed frozen seed 0 run.
        # Note: 60.87 and 54.24 are transcribed verbatim from the initial `--seeds 0`
        # timing run's stdout log (best_val_f1=0.6087 for LNN-GA, 0.5424 for Hybrid-GA),
        # because the original timing CSV only stored final test metrics and configs.
        s0_df = pd.read_csv(args.merge_seed0)
        lnn0 = s0_df[s0_df["model_key"] == "ga_lnn"].iloc[0]
        hyb0 = s0_df[s0_df["model_key"] == "stage4_full"].iloc[0]
        all_ga_records.append(
            {
                "seed": 0,
                "ga_type": "LNN-GA",
                "best_val_macro_f1": 60.87,
                "ga_time_sec": float(lnn0["ga_time_sec"]),
                "best_config": str(lnn0["config"]),
            }
        )
        all_ga_records.append(
            {
                "seed": 0,
                "ga_type": "Hybrid-GA",
                "best_val_macro_f1": 54.24,
                "ga_time_sec": float(hyb0["ga_time_sec"]),
                "best_config": str(hyb0["config"]),
            }
        )

    for s in args.seeds:
        rows, sw, ep_logs, ga_recs, tc = run_one_seed(s, X, y)
        all_rows.extend(rows)
        seed_times.append(sw)
        all_epoch_logs.extend(ep_logs)
        all_ga_records.extend(ga_recs)
        test_counts_by_seed[s] = tc

    os.makedirs("results", exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    per_seed_path = f"results/ecg5000_per_seed{suffix}.csv"

    # Save flat CSV (serialize list fields cleanly)
    flat_rows = []
    for r in all_rows:
        fr = dict(r)
        for c_i, rec in enumerate(fr.pop("per_class_recall")):
            fr[f"recall_c{c_i}"] = rec
        fr["confusion_matrix"] = json.dumps(fr["confusion_matrix"])
        flat_rows.append(fr)

    df = pd.DataFrame(flat_rows)
    if args.merge_seed0:
        s0_df = pd.read_csv(args.merge_seed0)
        df = pd.concat([s0_df, df], ignore_index=True).sort_values(["seed", "model_key"]).reset_index(drop=True)

    df.to_csv(per_seed_path, index=False)
    pd.DataFrame(all_epoch_logs).to_csv(f"results/ecg5000_epoch_logs{suffix}.csv", index=False)
    pd.DataFrame(all_ga_records).to_csv(f"results/ecg5000_ga_summary{suffix}.csv", index=False)
    print(f"\nSaved per-seed results to {per_seed_path}", flush=True)
    print(f"Test class counts per seed: {test_counts_by_seed}", flush=True)

    unique_seeds = sorted(df["seed"].unique().tolist())
    if len(unique_seeds) == 1:
        proj_5 = seed_times[0] * 5 / 60.0
        print(
            f"\n[TIMING PROJECTION] 1 seed took {seed_times[0]/60:.2f} min -> "
            f"Projected 5-seed total: ~{proj_5:.1f} min",
            flush=True,
        )
    else:
        from scipy import stats

        model_order = ["logreg", "cnn1d", "plain_lnn", "ga_lnn", "stage4_full"]
        sum_rows = []
        for mk in model_order:
            sub = df[df["model_key"] == mk]
            cm_sum = np.sum([np.array(json.loads(s)) for s in sub["confusion_matrix"]], axis=0)
            # Per-class recall computed on summed 5-seed confusion matrix
            summed_recalls = [
                round(float(cm_sum[c, c] / cm_sum[c].sum()) * 100, 2) if cm_sum[c].sum() > 0 else 0.0
                for c in range(N_CLASSES)
            ]
            sum_rows.append(
                {
                    "model": sub["model"].iloc[0],
                    "macro_f1_mean": round(sub["test_macro_f1"].mean(), 2),
                    "macro_f1_std": round(sub["test_macro_f1"].std(ddof=1), 2),
                    "bal_acc_mean": round(sub["test_balanced_acc"].mean(), 2),
                    "bal_acc_std": round(sub["test_balanced_acc"].std(ddof=1), 2),
                    "acc_mean": round(sub["test_accuracy"].mean(), 2),
                    "acc_std": round(sub["test_accuracy"].std(ddof=1), 2),
                    "summed_recalls_c0_c4": str(summed_recalls),
                    "params_mean": int(round(sub["trainable_params"].mean())),
                    "train_time_mean_s": round(sub["train_time_sec"].mean(), 1),
                    "ga_time_mean_s": round(sub["ga_time_sec"].mean(), 1),
                }
            )
            print(f"\nSummed Confusion Matrix ({sub['model'].iloc[0]}, {len(unique_seeds)} seeds, N={int(cm_sum.sum())}):\n{cm_sum}")
            print(f"Summed Per-Class Recall c0..c4 (%): {summed_recalls}")

        sum_df = pd.DataFrame(sum_rows)
        sum_df.to_csv(f"results/ecg5000_summary{suffix}.csv", index=False)
        print("\n========== ECG5000 SUMMARY (5 seeds, 60/20/20 stratified) ==========")
        print(sum_df.to_string(index=False))

        comps = [
            ("Logistic Regression vs Small 1D-CNN", "logreg", "cnn1d"),
            ("Logistic Regression vs Plain LNN", "logreg", "plain_lnn"),
            ("Logistic Regression vs Stage 4", "logreg", "stage4_full"),
            ("Logistic Regression vs GA-tuned LNN", "logreg", "ga_lnn"),
            ("Stage 4 vs GA-tuned LNN", "stage4_full", "ga_lnn"),
            ("Stage 4 vs Plain LNN", "stage4_full", "plain_lnn"),
            ("GA-tuned LNN vs Plain LNN", "ga_lnn", "plain_lnn"),
            ("Plain LNN vs Small 1D-CNN", "plain_lnn", "cnn1d"),
        ]
        n = len(unique_seeds)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        p_rows = []
        for label, ka, kb in comps:
            sa = df[df["model_key"] == ka].sort_values("seed")["test_macro_f1"].values
            sb = df[df["model_key"] == kb].sort_values("seed")["test_macro_f1"].values
            diffs = sa - sb
            mean_d = float(np.mean(diffs))
            std_d = float(np.std(diffs, ddof=1))
            half_ci = t_crit * std_d / np.sqrt(n)
            p_rows.append(
                {
                    "comparison": label,
                    "per_seed_diffs": [round(float(d), 2) for d in diffs],
                    "mean_diff_pp": round(mean_d, 2),
                    "std_pp": round(std_d, 2),
                    "ci95_low": round(mean_d - half_ci, 2),
                    "ci95_high": round(mean_d + half_ci, 2),
                }
            )
        p_df = pd.DataFrame(p_rows)
        p_df.to_csv(f"results/ecg5000_paired_diffs{suffix}.csv", index=False)
        print("\n========== PAIRED MACRO F1 DIFFERENCES (A - B, pp, 95% t-CI) ==========")
        print(p_df.to_string(index=False))


if __name__ == "__main__":
    main()
