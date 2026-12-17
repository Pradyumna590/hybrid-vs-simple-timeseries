"""
verify_suite.py
---------------
Strict, frozen verification suite for the DL hybridization project:
  1. Frozen architectures & hyperparameters (no post-hoc tuning on test data).
  2. Fresh, untouched test set of 2,400 samples (seed=20261217, never used before),
     explicitly checked for zero overlap with train/val.
  3. Validation data ONLY used for GA fitness, checkpointing, and model selection.
     Test data is touched ONLY once per trained model for final scoring.
  4. Equal 45-epoch budget with the same best-val-checkpoint rule (train_utils.train_model)
     across 5 seeds [0, 1, 2, 3, 4] on identical data splits for every stage.
  5. Includes both required ablations:
       - Ablation A: LNN with its own GA search (same pop_size=8, generations=6, eval_epochs=6)
       - Ablation B: LNN (GA-tuned) + Reservoir readout (no KAN, no Neural ODE)
  6. Reports mean +/- std for accuracy & macro F1, per-seed results, paired per-seed
     differences, parameter counts, training time, and GA search time separately.
  7. Saves raw per-seed results to results/verification_per_seed.csv and summary tables.
"""

import copy
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from data import generate_dataset
from ga_optimize import SEARCH_SPACE, run_ga
from hybrids import BestPipeline, Hybrid1_KAN_NODE, Hybrid2_LNN_KAN_NODE
from kan import KAN
from lnn import LiquidNeuralNetwork, LNNClassifier
from node import NeuralODEClassifier
from reservoir import ReservoirReadout
from train_utils import evaluate_full_metrics, train_model

DATA_SEED = 42
TEST_SEED = 20261217  # Never used before; fresh held-out test distribution
N_TEST_SAMPLES = 2400
GA_SEED = 42
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 45
HIDDEN_DIM = 32
RESERVOIR_DIM = 256
GA_POP_SIZE = 8
GA_GENERATIONS = 6
GA_EVAL_EPOCHS = 6
BATCH_SIZE = 32
MAX_WORKERS = 5
TORCH_THREADS_PER_WORKER = 2


class KANClassifier(nn.Module):
    """Frozen Stage 0 KAN baseline (identical to main.py)."""

    def __init__(self, in_dim, hidden_dim, n_classes, grid_size=8):
        super().__init__()
        self.kan = KAN([in_dim, hidden_dim, n_classes], grid_size=grid_size)

    def forward(self, x):
        return self.kan(x.mean(dim=1))


class LNNReservoirAblation(nn.Module):
    """Ablation B: GA-tuned LNN + Reservoir readout (without KAN or Neural ODE)."""

    def __init__(self, in_dim, hidden_dim, n_classes, lnn_dt=0.1, reservoir_dim=256):
        super().__init__()
        self.lnn = LiquidNeuralNetwork(in_dim, hidden_dim, dt=lnn_dt)
        self.readout = ReservoirReadout(
            hidden_dim, reservoir_dim=reservoir_dim, n_classes=n_classes
        )

    def forward(self, x):
        h = self.lnn(x)
        return self.readout(h)


def build_datasets():
    """Creates train (840) / val (180) from DATA_SEED=42 and a completely fresh
    held-out test set (2400) from TEST_SEED=20261217, and verifies zero overlap."""
    X_tv, y_tv = generate_dataset(n_samples=1200, seed=DATA_SEED)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_tv, y_tv, test_size=0.3, random_state=DATA_SEED, stratify=y_tv
    )
    X_val, _old_test_X, y_val, _old_test_y = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=DATA_SEED, stratify=y_temp
    )

    X_test, y_test = generate_dataset(n_samples=N_TEST_SAMPLES, seed=TEST_SEED)

    # Confirm zero overlap between train/val and the fresh test set
    tv_flat = np.concatenate([X_train, X_val], axis=0).reshape(-1, X_train.shape[1] * X_train.shape[2])
    test_flat = X_test.reshape(-1, X_test.shape[1] * X_test.shape[2])
    tv_bytes = set(row.tobytes() for row in tv_flat)
    exact_overlap = sum(1 for row in test_flat if row.tobytes() in tv_bytes)

    # Compute minimum pairwise L2 distance between test and train+val
    # (chunked to keep memory low)
    min_l2 = float("inf")
    tv_t = torch.tensor(tv_flat, dtype=torch.float32)
    for start in range(0, len(test_flat), 400):
        chunk = torch.tensor(test_flat[start:start + 400], dtype=torch.float32)
        dists = torch.cdist(chunk, tv_t)
        min_l2 = min(min_l2, float(dists.min().item()))

    assert exact_overlap == 0, f"Overlap detected: {exact_overlap} samples!"
    assert min_l2 > 0.0, "Zero-distance duplicate detected!"

    return (
        (X_train, y_train),
        (X_val, y_val),
        (X_test, y_test),
        {"exact_overlap": exact_overlap, "min_l2_distance": min_l2},
    )


def make_loader(X, y, shuffle=False):
    ds = torch.utils.data.TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def run_lnn_ga(in_dim, n_classes, train_loader, val_loader,
               pop_size=GA_POP_SIZE, generations=GA_GENERATIONS,
               eval_epochs=GA_EVAL_EPOCHS, device="cpu"):
    """GA search for standalone LNN using the exact same GA operators, population,
    generations, eval_epochs, and search values (hidden_dim, lnn_dt) as Hybrid GA.
    Uses ONLY train_loader and val_loader."""
    lnn_space = {
        "hidden_dim": SEARCH_SPACE["hidden_dim"],
        "lnn_dt": SEARCH_SPACE["lnn_dt"],
    }

    def rand_ind():
        return {g: random.choice(v) for g, v in lnn_space.items()}

    def xover(a, b):
        return {g: (a[g] if random.random() < 0.5 else b[g]) for g in lnn_space}

    def mut(ind, p=0.25):
        out = copy.deepcopy(ind)
        for g, vals in lnn_space.items():
            if random.random() < p:
                out[g] = random.choice(vals)
        return out

    def tourney(pop, fits, k=3):
        idxs = random.sample(range(len(pop)), k)
        return pop[max(idxs, key=lambda i: fits[i])]

    population = [rand_ind() for _ in range(pop_size)]
    best_ind, best_fit = None, -1.0
    history = []

    for gen in range(generations):
        fits = []
        for ind in population:
            model = LNNClassifier(
                in_dim=in_dim,
                hidden_dim=ind["hidden_dim"],
                n_classes=n_classes,
                dt=ind["lnn_dt"],
            )
            _, val_acc = train_model(
                model, train_loader, val_loader, epochs=eval_epochs, device=device
            )
            fits.append(val_acc)

        gen_best_idx = max(range(len(population)), key=lambda i: fits[i])
        if fits[gen_best_idx] > best_fit:
            best_fit = fits[gen_best_idx]
            best_ind = copy.deepcopy(population[gen_best_idx])

        history.append(best_fit)
        print(
            f"  LNN-GA generation {gen+1}/{generations}: "
            f"best_val_acc_so_far={best_fit:.4f}  best_config={best_ind}",
            flush=True,
        )

        new_pop = [copy.deepcopy(population[gen_best_idx])]
        while len(new_pop) < pop_size:
            p1 = tourney(population, fits)
            p2 = tourney(population, fits)
            new_pop.append(mut(xover(p1, p2)))
        population = new_pop

    return best_ind, best_fit, history


def build_model(stage_key, in_dim, n_classes, hybrid_cfg, lnn_cfg):
    if stage_key == "stage0_kan":
        return KANClassifier(in_dim, HIDDEN_DIM, n_classes)
    if stage_key == "stage0_node_mlp":
        return NeuralODEClassifier(in_dim, HIDDEN_DIM, n_classes, dynamics="mlp")
    if stage_key == "stage0_lnn":
        return LNNClassifier(in_dim, HIDDEN_DIM, n_classes)
    if stage_key == "stage1_hybrid1":
        return Hybrid1_KAN_NODE(in_dim, HIDDEN_DIM, n_classes)
    if stage_key == "stage2_hybrid2":
        return Hybrid2_LNN_KAN_NODE(in_dim, HIDDEN_DIM, n_classes)
    if stage_key == "ablation_a_lnn_ga":
        return LNNClassifier(
            in_dim, lnn_cfg["hidden_dim"], n_classes, dt=lnn_cfg["lnn_dt"]
        )
    if stage_key == "ablation_b_lnn_ga_res":
        return LNNReservoirAblation(
            in_dim,
            lnn_cfg["hidden_dim"],
            n_classes,
            lnn_dt=lnn_cfg["lnn_dt"],
            reservoir_dim=RESERVOIR_DIM,
        )
    if stage_key == "stage3_hybrid3_ga":
        return Hybrid2_LNN_KAN_NODE(
            in_dim,
            hybrid_cfg["hidden_dim"],
            n_classes,
            grid_size=hybrid_cfg["grid_size"],
            solver=hybrid_cfg["solver"],
            lnn_dt=hybrid_cfg["lnn_dt"],
        )
    if stage_key == "stage4_best_pipeline":
        return BestPipeline(
            in_dim,
            hybrid_cfg["hidden_dim"],
            n_classes,
            grid_size=hybrid_cfg["grid_size"],
            solver=hybrid_cfg["solver"],
            lnn_dt=hybrid_cfg["lnn_dt"],
            reservoir_dim=RESERVOIR_DIM,
        )
    raise ValueError(f"Unknown stage_key: {stage_key}")


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    total_buffers = sum(b.numel() for b in model.buffers())
    return trainable, total_params + total_buffers


def train_and_eval_worker(args):
    """Worker function for one (stage, seed) run.
    Validation data ONLY is passed to train_model; test_loader is ONLY scored once
    after training finishes and best validation checkpoint is restored."""
    (
        stage_key,
        stage_label,
        seed,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        in_dim,
        n_classes,
        hybrid_cfg,
        lnn_cfg,
        ga_time_sec,
    ) = args

    torch.set_num_threads(TORCH_THREADS_PER_WORKER)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)
    test_loader = make_loader(X_test, y_test, shuffle=False)

    model = build_model(stage_key, in_dim, n_classes, hybrid_cfg, lnn_cfg)
    trainable_params, total_params_and_buffers = count_parameters(model)

    t0 = time.time()
    # STRICT ISOLATION: only train_loader and val_loader are used for training & checkpointing
    model, best_val_acc = train_model(
        model, train_loader, val_loader, epochs=EPOCHS, device="cpu", verbose=False
    )
    train_time = time.time() - t0

    # STRICT ISOLATION: test_loader is evaluated ONCE after training & checkpoint restoration
    test_metrics = evaluate_full_metrics(model, test_loader, device="cpu")

    return {
        "stage_key": stage_key,
        "stage": stage_label,
        "seed": seed,
        "test_accuracy": round(test_metrics["accuracy"] * 100, 4),
        "test_precision": round(test_metrics["precision"] * 100, 4),
        "test_recall": round(test_metrics["recall"] * 100, 4),
        "test_f1": round(test_metrics["f1"] * 100, 4),
        "best_val_acc": round(best_val_acc * 100, 4),
        "trainable_params": trainable_params,
        "total_params_incl_buffers": total_params_and_buffers,
        "train_time_sec": round(train_time, 2),
        "ga_search_time_sec": round(ga_time_sec, 2),
    }


def main():
    t_suite_start = time.time()
    (X_train, y_train), (X_val, y_val), (X_test, y_test), overlap_info = build_datasets()
    in_dim = X_train.shape[2]
    n_classes = int(len(np.unique(y_train)))

    print("=== Dataset Verification ===", flush=True)
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Fresh Test: {X_test.shape}", flush=True)
    print(f"Train class counts: {np.bincount(y_train)}", flush=True)
    print(f"Val   class counts: {np.bincount(y_val)}", flush=True)
    print(f"Test  class counts: {np.bincount(y_test)}", flush=True)
    print(
        f"Overlap check: exact_overlap={overlap_info['exact_overlap']}, "
        f"min_L2_distance={overlap_info['min_l2_distance']:.4f}",
        flush=True,
    )

    train_loader_ga = make_loader(X_train, y_train, shuffle=True)
    val_loader_ga = make_loader(X_val, y_val, shuffle=False)

    # 1. Hybrid GA search (validation data ONLY)
    print("\n=== Running Hybrid GA Search (train/val ONLY) ===", flush=True)
    random.seed(GA_SEED)
    np.random.seed(GA_SEED)
    torch.manual_seed(GA_SEED)
    t0 = time.time()
    hybrid_cfg, hybrid_ga_val, hybrid_ga_hist = run_ga(
        in_dim,
        n_classes,
        train_loader_ga,
        val_loader_ga,
        pop_size=GA_POP_SIZE,
        generations=GA_GENERATIONS,
        eval_epochs=GA_EVAL_EPOCHS,
        device="cpu",
        verbose=True,
    )
    hybrid_ga_time = time.time() - t0
    print(
        f"Hybrid GA done in {hybrid_ga_time:.1f}s | best_val={hybrid_ga_val*100:.2f}% | cfg={hybrid_cfg}",
        flush=True,
    )

    # 2. LNN-only GA search (Ablation 5a, same pop/generations/eval_epochs, validation data ONLY)
    print("\n=== Running LNN-only GA Search (train/val ONLY) ===", flush=True)
    random.seed(GA_SEED)
    np.random.seed(GA_SEED)
    torch.manual_seed(GA_SEED)
    t0 = time.time()
    lnn_cfg, lnn_ga_val, lnn_ga_hist = run_lnn_ga(
        in_dim,
        n_classes,
        train_loader_ga,
        val_loader_ga,
        pop_size=GA_POP_SIZE,
        generations=GA_GENERATIONS,
        eval_epochs=GA_EVAL_EPOCHS,
        device="cpu",
    )
    lnn_ga_time = time.time() - t0
    print(
        f"LNN GA done in {lnn_ga_time:.1f}s | best_val={lnn_ga_val*100:.2f}% | cfg={lnn_cfg}",
        flush=True,
    )

    stages = [
        ("stage0_kan", "Stage 0: KAN (baseline)", 0.0),
        ("stage0_node_mlp", "Stage 0: Neural ODE / MLP (baseline)", 0.0),
        ("stage0_lnn", "Stage 0: LNN (baseline)", 0.0),
        ("stage1_hybrid1", "Stage 1: Hybrid 1 (KAN + Neural ODE)", 0.0),
        ("stage2_hybrid2", "Stage 2: Hybrid 2 (LNN + KAN + Neural ODE)", 0.0),
        ("ablation_a_lnn_ga", "Ablation A: LNN (GA-tuned)", lnn_ga_time),
        ("ablation_b_lnn_ga_res", "Ablation B: LNN (GA-tuned) + Reservoir", lnn_ga_time),
        ("stage3_hybrid3_ga", "Stage 3: Hybrid 3 (GA-tuned Hybrid 2)", hybrid_ga_time),
        ("stage4_best_pipeline", "Stage 4: Best Pipeline (GA-Hybrid2 + Reservoir)", hybrid_ga_time),
    ]

    all_rows = []
    print(f"\n=== Training All {len(stages)} Stages x {len(SEEDS)} Seeds ({EPOCHS} epochs each) ===", flush=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for stage_key, stage_label, ga_time in stages:
            t_stage = time.time()
            jobs = [
                (
                    stage_key,
                    stage_label,
                    seed,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    in_dim,
                    n_classes,
                    hybrid_cfg,
                    lnn_cfg,
                    ga_time,
                )
                for seed in SEEDS
            ]
            stage_results = list(ex.map(train_and_eval_worker, jobs))
            all_rows.extend(stage_results)
            accs = [r["test_accuracy"] for r in stage_results]
            f1s = [r["test_f1"] for r in stage_results]
            print(
                f"  {stage_label:48s} | "
                f"Acc={np.mean(accs):.2f} +/- {np.std(accs, ddof=1):.2f}% | "
                f"F1={np.mean(f1s):.2f} +/- {np.std(f1s, ddof=1):.2f}% | "
                f"wall={time.time()-t_stage:.1f}s",
                flush=True,
            )

    os.makedirs("results", exist_ok=True)
    per_seed_df = pd.DataFrame(all_rows)
    per_seed_df.to_csv("results/verification_per_seed.csv", index=False)

    # Summary table (mean +/- std across 5 seeds)
    summary_rows = []
    for stage_key, stage_label, ga_time in stages:
        sub = per_seed_df[per_seed_df["stage_key"] == stage_key]
        summary_rows.append(
            {
                "stage_key": stage_key,
                "stage": stage_label,
                "acc_mean": round(sub["test_accuracy"].mean(), 2),
                "acc_std": round(sub["test_accuracy"].std(ddof=1), 2),
                "f1_mean": round(sub["test_f1"].mean(), 2),
                "f1_std": round(sub["test_f1"].std(ddof=1), 2),
                "trainable_params": int(sub["trainable_params"].iloc[0]),
                "total_params_incl_buffers": int(sub["total_params_incl_buffers"].iloc[0]),
                "train_time_mean_sec": round(sub["train_time_sec"].mean(), 2),
                "ga_search_time_sec": round(ga_time, 2),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("results/verification_summary.csv", index=False)

    # Paired per-seed differences
    comparisons = [
        ("Stage 4 vs Stage 3", "stage4_best_pipeline", "stage3_hybrid3_ga"),
        ("Stage 3 vs Stage 2", "stage3_hybrid3_ga", "stage2_hybrid2"),
        ("Stage 3 vs Tuned LNN (Ablation A)", "stage3_hybrid3_ga", "ablation_a_lnn_ga"),
        ("Stage 4 vs Tuned LNN (Ablation A)", "stage4_best_pipeline", "ablation_a_lnn_ga"),
        ("Tuned LNN vs Plain LNN (Stage 0)", "ablation_a_lnn_ga", "stage0_lnn"),
        ("Stage 4 vs Tuned LNN+Res (Ablation B)", "stage4_best_pipeline", "ablation_b_lnn_ga_res"),
        ("Tuned LNN+Res vs Tuned LNN", "ablation_b_lnn_ga_res", "ablation_a_lnn_ga"),
    ]
    paired_rows = []
    for label, key_a, key_b in comparisons:
        sub_a = per_seed_df[per_seed_df["stage_key"] == key_a].sort_values("seed")
        sub_b = per_seed_df[per_seed_df["stage_key"] == key_b].sort_values("seed")
        acc_diffs = sub_a["test_accuracy"].values - sub_b["test_accuracy"].values
        f1_diffs = sub_a["test_f1"].values - sub_b["test_f1"].values
        for s, da, df1 in zip(SEEDS, acc_diffs, f1_diffs):
            paired_rows.append(
                {
                    "comparison": label,
                    "seed": s,
                    "acc_diff_pct": round(float(da), 4),
                    "f1_diff_pct": round(float(df1), 4),
                }
            )
        paired_rows.append(
            {
                "comparison": label,
                "seed": "MEAN_STD",
                "acc_diff_pct": f"{np.mean(acc_diffs):+.2f} +/- {np.std(acc_diffs, ddof=1):.2f}",
                "f1_diff_pct": f"{np.mean(f1_diffs):+.2f} +/- {np.std(f1_diffs, ddof=1):.2f}",
            }
        )
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv("results/verification_paired_diffs.csv", index=False)

    with open("results/verification_ga_configs.txt", "w") as f:
        f.write(f"Test set: n={N_TEST_SAMPLES}, seed={TEST_SEED}, overlap={overlap_info}\n")
        f.write(f"Hybrid GA ({hybrid_ga_time:.2f}s): best_val={hybrid_ga_val*100:.2f}%, cfg={hybrid_cfg}\n")
        f.write(f"Hybrid GA history: {hybrid_ga_hist}\n")
        f.write(f"LNN GA ({lnn_ga_time:.2f}s): best_val={lnn_ga_val*100:.2f}%, cfg={lnn_cfg}\n")
        f.write(f"LNN GA history: {lnn_ga_hist}\n")

    print("\n\n========== VERIFICATION SUMMARY (5 seeds, 45 epochs, fresh 2400-sample test) ==========")
    print(summary_df.drop(columns=["stage_key"]).to_string(index=False))

    print("\n========== PAIRED PER-SEED DIFFERENCES (A - B, percentage points) ==========")
    print(paired_df[paired_df["seed"] == "MEAN_STD"].to_string(index=False))

    print(f"\nTotal verification suite wall time: {(time.time() - t_suite_start)/60:.1f} min")
    print("Saved: results/verification_per_seed.csv, results/verification_summary.csv, results/verification_paired_diffs.csv")


if __name__ == "__main__":
    main()
