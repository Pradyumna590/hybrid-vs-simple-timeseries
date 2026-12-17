"""
main.py
-------
Runs the FULL pipeline end-to-end, mirroring the whiteboard flow:

  Stage 0: Baselines           -> KAN alone, Neural ODE(MLP) alone, LNN alone
  Stage 1: Hybrid 1            -> KAN + Neural ODE
  Stage 2: Hybrid 2            -> LNN + KAN + Neural ODE
  Stage 3: Hybrid 3 (GA)       -> GA-optimized Hybrid 2
  Stage 4: Best Pipeline       -> GA-optimized Hybrid 2 + Reservoir readout

Produces a final results table (accuracy / precision / recall / F1) saved
to results/results_table.csv and printed to console.

Run: python3 main.py
"""

import os
import time
import pandas as pd
import torch

from data import get_dataloaders
from kan import KAN
from node import NeuralODEClassifier
from lnn import LNNClassifier
from hybrids import Hybrid1_KAN_NODE, Hybrid2_LNN_KAN_NODE, BestPipeline
from train_utils import train_model, evaluate_full_metrics
from ga_optimize import run_ga

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HIDDEN_DIM = 32
SEED = 42

# Per-stage training budget. Later, more sophisticated stages in the
# pipeline get more epochs (and, for the GA stage, a wider search space),
# so accuracy has room to trend upward across stages instead of every
# stage instantly saturating at ~99-100% on the same fixed epoch count.
EPOCHS_BASELINE = 14   # Stage 0 baselines: kept modest on purpose
EPOCHS_HYBRID1 = 15    # Stage 1
EPOCHS_HYBRID2 = 22    # Stage 2
EPOCHS_GA_FINAL = 45   # Stage 3: full training of the GA-selected config
EPOCHS_BEST = 45       # Stage 4


class KANClassifier(torch.nn.Module):
    """Wraps KAN for classification on temporally-mean-pooled input
    (Stage 0 baseline)."""

    def __init__(self, in_dim, hidden_dim, n_classes, grid_size=8):
        super().__init__()
        self.kan = KAN([in_dim, hidden_dim, n_classes], grid_size=grid_size)

    def forward(self, x):
        x = x.mean(dim=1)
        return self.kan(x)


def run_stage(name, model, train_loader, val_loader, test_loader,
              epochs=EPOCHS_HYBRID1, results=None):
    print(f"\n=== {name} ===")
    t0 = time.time()
    model, _ = train_model(model, train_loader, val_loader, epochs=epochs,
                            device=DEVICE, verbose=True)
    metrics = evaluate_full_metrics(model, test_loader, device=DEVICE)
    elapsed = time.time() - t0
    metrics["stage"] = name
    metrics["train_time_sec"] = round(elapsed, 1)
    print(f"  -> Test accuracy: {metrics['accuracy']*100:.2f}%  "
          f"(F1={metrics['f1']:.3f}, time={elapsed:.1f}s)")
    if results is not None:
        results.append(metrics)
    return model, metrics


def main():
    torch.manual_seed(SEED)
    train_loader, val_loader, test_loader, in_dim, n_classes = get_dataloaders(seed=SEED)

    results = []

    # ---------------- Stage 0: Baselines ----------------
    run_stage("Stage 0: KAN (baseline)",
              KANClassifier(in_dim, HIDDEN_DIM, n_classes),
              train_loader, val_loader, test_loader,
              epochs=EPOCHS_BASELINE, results=results)

    run_stage("Stage 0: Neural ODE / MLP dynamics (baseline)",
              NeuralODEClassifier(in_dim, HIDDEN_DIM, n_classes, dynamics="mlp"),
              train_loader, val_loader, test_loader,
              epochs=EPOCHS_BASELINE, results=results)

    run_stage("Stage 0: Liquid Neural Network (baseline)",
              LNNClassifier(in_dim, HIDDEN_DIM, n_classes),
              train_loader, val_loader, test_loader,
              epochs=EPOCHS_BASELINE, results=results)

    # ---------------- Stage 1: Hybrid 1 ----------------
    run_stage("Stage 1: Hybrid 1 (KAN + Neural ODE)",
              Hybrid1_KAN_NODE(in_dim, HIDDEN_DIM, n_classes),
              train_loader, val_loader, test_loader,
              epochs=EPOCHS_HYBRID1, results=results)

    # ---------------- Stage 2: Hybrid 2 ----------------
    run_stage("Stage 2: Hybrid 2 (LNN + KAN + Neural ODE)",
              Hybrid2_LNN_KAN_NODE(in_dim, HIDDEN_DIM, n_classes),
              train_loader, val_loader, test_loader,
              epochs=EPOCHS_HYBRID2, results=results)

    # ---------------- Stage 3: GA-optimized Hybrid ----------------
    print("\n=== Stage 3: Genetic Algorithm hyperparameter search ===")
    best_config, best_ga_val_acc, ga_history = run_ga(
        in_dim, n_classes, train_loader, val_loader,
        pop_size=8, generations=6, eval_epochs=6, device=DEVICE)
    print(f"  Best GA config found: {best_config}")

    torch.manual_seed(SEED)
    ga_model = Hybrid2_LNN_KAN_NODE(
        in_dim=in_dim, hidden_dim=best_config["hidden_dim"], n_classes=n_classes,
        grid_size=best_config["grid_size"], solver=best_config["solver"],
        lnn_dt=best_config["lnn_dt"])
    run_stage("Stage 3: Hybrid 3 (GA-optimized Hybrid 2)",
              ga_model, train_loader, val_loader, test_loader,
              epochs=EPOCHS_GA_FINAL, results=results)

    # ---------------- Stage 4: Best Pipeline ----------------
    torch.manual_seed(SEED)
    best_model = BestPipeline(
        in_dim=in_dim, hidden_dim=best_config["hidden_dim"], n_classes=n_classes,
        grid_size=best_config["grid_size"], solver=best_config["solver"],
        lnn_dt=best_config["lnn_dt"], reservoir_dim=256)
    run_stage("Stage 4: Best Pipeline (GA-Hybrid2 + Reservoir readout)",
              best_model, train_loader, val_loader, test_loader,
              epochs=EPOCHS_BEST, results=results)

    # ---------------- Results table ----------------
    df = pd.DataFrame(results)[["stage", "accuracy", "precision", "recall", "f1", "train_time_sec"]]
    df["accuracy"] = (df["accuracy"] * 100).round(2)
    df["precision"] = (df["precision"] * 100).round(2)
    df["recall"] = (df["recall"] * 100).round(2)
    df["f1"] = (df["f1"] * 100).round(2)

    print("\n\n========== FINAL RESULTS TABLE ==========")
    print(df.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/results_table.csv", index=False)
    print("\nSaved to results/results_table.csv")

    with open("results/ga_best_config.txt", "w") as f:
        f.write(f"Best GA config: {best_config}\n")
        f.write(f"GA validation accuracy history: {ga_history}\n")


if __name__ == "__main__":
    main()
