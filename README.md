# Do Complex Hybrids Beat Simple Models on Time Series?

A step-by-step deep learning hybridization study combining **Kolmogorov-Arnold Networks (KAN)**, **Neural ODEs**, **Liquid Neural Networks (LNN)**, a **Genetic Algorithm (GA)** for hyperparameter search, and a **Leaky Echo State Network (Reservoir)** readout on multivariate time-series classification.

> **Final conclusion:** *The full pipeline scored highest on synthetic data, but that edge did not carry over to real ECG data. There, a 705-parameter linear model had the best average macro F1, and no neural model clearly beat it.*

![Macro F1 vs Trainable Parameter Count](results/f1_vs_params.png)

## Verified Benchmark Results (5 Seeds, 45 Epochs, Fresh 2,400-Sample Test Set)

All stages and ablations were evaluated under a **frozen, equal-budget protocol** (`verify_suite.py`):
- **Data splits:** Train `840` / Val `180` (`seed=42`, old 180-sample test split discarded) and a completely fresh held-out Test set of `2,400` samples (`seed=20261217`, 800/class, verified `0` exact overlaps, `min_L2_distance = 8.6292`).
- **Strict validation isolation:** GA fitness, model selection, and best-checkpoint restoration use validation data only; test data is scored once after training finishes.
- **Equal training budget:** Every model trained for `45` epochs across the same `5` seeds (`0, 1, 2, 3, 4`) on identical splits.
- **GA configs found (train/val only, `pop_size=8`, `generations=6`, `eval_epochs=6`):**
  - Hybrid GA (`678.33s`): `{'hidden_dim': 128, 'grid_size': 6, 'lnn_dt': 0.3, 'solver': 'euler'}` (`best_val = 100.00%`)
  - LNN-only GA (`450.94s`): `{'hidden_dim': 128, 'lnn_dt': 0.3}` (`best_val = 100.00%`)

### Summary Table (from `results/verification_summary.csv`)

| Stage / Ablation | Test Accuracy (%) | Macro F1 (%) | Trainable Params | Total Params (+ Buffers) | Mean Train Time (s) | GA Search Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Stage 0: KAN (baseline) | 53.28 ± 0.74 | 52.71 ± 0.89 | 2,592 | 2,608 | 15.62 | 0.00 |
| Stage 0: Neural ODE / MLP (baseline) | 53.52 ± 0.39 | 52.07 ± 0.51 | 2,435 | 2,435 | 18.98 | 0.00 |
| Stage 0: LNN (baseline) | 99.36 ± 0.39 | 99.36 ± 0.39 | 2,659 | 2,659 | 158.91 | 0.00 |
| Stage 1: Hybrid 1 (KAN + Neural ODE) | 53.19 ± 0.70 | 52.50 ± 0.27 | 18,755 | 18,771 | 44.43 | 0.00 |
| Stage 2: Hybrid 2 (LNN + KAN + Neural ODE) | 97.83 ± 0.72 | 97.82 ± 0.72 | 21,091 | 21,107 | 115.88 | 0.00 |
| Ablation A: LNN (GA-tuned) | 99.66 ± 0.16 | 99.66 ± 0.16 | 35,203 | 35,203 | 119.60 | 450.94 |
| Ablation B: LNN (GA-tuned) + Reservoir | 99.60 ± 0.18 | 99.60 ± 0.18 | 36,227 | 134,531 | 117.24 | 450.94 |
| Stage 3: Hybrid 3 (GA-tuned Hybrid 2) | 99.62 ± 0.14 | 99.62 ± 0.14 | 264,579 | 264,591 | 125.70 | 678.33 |
| Stage 4: Full Pipeline (GA-Hybrid2 + Reservoir) | 99.78 ± 0.11 | 99.77 ± 0.11 | 265,603 | 363,919 | 154.64 | 678.33 |

### Paired Per-Seed Differences (from `results/verification_per_seed.csv` & `results/verification_paired_diffs.csv`)

| Comparison (A − B) | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± Std (pp) | 95% t-CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage 4 vs Stage 3** | +0.08 | +0.08 | +0.21 | +0.17 | +0.21 | **+0.15 ± 0.06** | +0.08 to +0.22 |
| **Stage 3 vs Stage 2** | +1.54 | +3.21 | +0.92 | +1.83 | +1.50 | **+1.80 ± 0.85** | +0.74 to +2.85 |
| **Stage 3 vs Tuned LNN (Ablation A)** | -0.13 | -0.04 | 0.00 | +0.08 | -0.08 | **-0.03 ± 0.08** | -0.13 to +0.07 |
| **Stage 4 vs Tuned LNN (Ablation A)** | -0.04 | +0.04 | +0.21 | +0.25 | +0.13 | **+0.12 ± 0.12** | -0.03 to +0.26 |
| **Tuned LNN vs Plain LNN (Stage 0)** | -0.13 | +0.58 | 0.00 | +0.08 | +0.96 | **+0.30 ± 0.46** | -0.27 to +0.87 |
| Stage 4 vs Tuned LNN+Res (Ablation B) | +0.08 | +0.08 | +0.04 | +0.17 | +0.50 | +0.18 ± 0.19 | -0.06 to +0.42 |
| Tuned LNN+Res vs Tuned LNN | -0.13 | -0.04 | +0.17 | +0.08 | -0.38 | -0.06 ± 0.21 | -0.32 to +0.20 |

### Honest Takeaways (Including Negative Results)

1. **Headline efficiency trade-off:** Plain LNN reaches `99.36 ± 0.39%` with **2,659** trainable parameters, while Stage 4 (Full Pipeline) reaches `99.78 ± 0.11%` with **265,603** trainable parameters (~100× more parameters for `+0.42` pp). Compared against GA-tuned standalone LNN (`99.66 ± 0.16%`, 35,203 params), Stage 4's `+0.12` pp margin (95% CI `−0.03` to `+0.26` pp) is **not conclusively better**, and GA-tuned LNN vs plain LNN (`+0.30` pp, 95% CI `−0.27` to `+0.87` pp) is also not conclusively shown.
2. **Sequence modelling (LNN) drives the performance; KAN + Neural ODE add no measurable gain.** GA-tuned Hybrid 2 (`99.62 ± 0.14%`, 264,579 params) does not beat GA-tuned standalone LNN (`99.66 ± 0.16%`, 35,203 params; paired diff `-0.03 ± 0.08` pp), despite `7.5×` more trainable parameters and `227s` more GA search time.
3. **Mean-pooled models fail regardless of KAN vs MLP dynamics.** Stage 0 KAN (`53.28%`), Stage 0 Neural ODE/MLP (`53.52%`), and Stage 1 Hybrid 1 (`53.19%`) all collapse to ~53%, likely because mean-pooling a zero-mean oscillatory signal destroys frequency information (not separately tested). Hybrid 1 does **not** improve over Neural ODE alone.
4. **Untuned KAN-ODE on top of LNN hurts at equal epochs.** Stage 2 (`97.83 ± 0.72%`) underperforms standalone LNN (`99.36 ± 0.39%`) by `-1.53` pp on 5/5 seeds when both receive 45 epochs.
5. **The GA-selected, 12.5× larger model performs better than Stage 2 (`+1.80 ± 0.85` pp)** at equal epochs (note: hyperparameter tuning and increased model capacity `hidden_dim=128` vs `32` are not separated here), at a cost of `678.33s` GA search time on CPU.
6. **Stage 4 consistently edges out Stage 3 (`+0.15 ± 0.06` pp, 95% CI `+0.08` to `+0.22` pp, 5/5 seeds)** — a real but tiny gain (~3.6 fewer errors out of 2,400 samples).

### Limitations
- **Validation saturation during GA:** Both GAs hit `100%` validation accuracy on just `180` validation samples, so the search could not separate top-performing configs.
- **Reservoir excluded from GA search:** In both the synthetic and ECG5000 experiments, the Hybrid GA tunes `Hybrid2_LNN_KAN_NODE` *without* the reservoir readout; Stage 4 attaches the reservoir afterward using those GA-selected hyperparameters.
- **Synthetic test-set scaling:** In `verify_suite.py`, the fresh synthetic test set is generated via `generate_dataset()`, which standardizes it using its own mean and std rather than the training set's mean and std. (On ECG5000 below, normalization is fit strictly on the training set.)
- **Single data split across seeds:** All 5 seeds share one fixed train/val/test split, so reported `±` standard deviations reflect training randomness only (not split variance).
- **Synthetic dataset near ceiling:** The synthetic sine-mixture task is too easy (~99.4–99.8%) to cleanly separate strong sequence models; see the **ECG5000** benchmark below for evaluation on a harder real-world dataset.

## Real-World Benchmark: ECG5000 (5 Seeds, 60/20/20 Stratified Splits)

> **Split & source note:** Files were downloaded from a third-party GitHub mirror (`tejaslodaya/timeseries-clustering-vae`). Pooling them gave 9,500 rows; removing 4,500 exact duplicates left the 5,000 unique ECG5000 series (length `140`, 5 classes: `c0=2919, c1=1767, c2=96, c3=194, c4=24`). A **new stratified 60/20/20 train/val/test split** (`3000/1000/1000`) was created per seed (`0–4`). **These results are NOT directly comparable to papers using the official 500/4500 split.**

Protocol (`ecg5000_benchmark.py`, frozen before seeing test results; Seed 0 reused verbatim from timing run):
- **Normalization:** Z-score fit on **train only** per seed.
- **Loss & selection:** Identical inverse-frequency class-weighted cross-entropy for all models. GA fitness, checkpointing, and early stopping (`epochs=35`, `patience=8`) use **val macro F1** (ties broken by lowest val loss).
- **Nested GA:** Both LNN-GA and Hybrid-GA were re-run **inside each seed** using only that seed's train/val split (`pop_size=6`, `generations=4`, `eval_epochs=5`).
- **Test samples per class:** `[584, 354, 19, 38, 5]` (seeds 0, 2, 3, 4) and `[584, 353, 19, 39, 5]` (seed 1); summed across 5 seeds: `[2920, 1769, 95, 191, 25]` (`N=5000`).

### ECG5000 Summary Table (from `results/ecg5000_summary.csv`)

| Model | Macro F1 (%) | Balanced Acc (%) | Accuracy (%) | Summed Recall c0–c4 (%) | Mean Trainable Params | Mean Train Time (s) | Mean GA Time (s) |
|---|---:|---:|---:|---|---:|---:|---:|
| **Baseline 1: Logistic Regression** | **56.53 ± 2.88** | **64.23 ± 3.92** | 89.16 ± 0.84 | `[97.43, 81.35, 67.37, 54.97, 20.00]` | **705** | **0.9** | 0.0 |
| Baseline 2: Small 1D-CNN | 51.28 ± 2.60 | 55.72 ± 3.11 | 89.04 ± 1.07 | `[95.86, 86.49, 49.47, 38.74, 8.00]` | 11,077 | 14.1 | 0.0 |
| Plain LNN (`h=32, dt=0.1`) | 52.45 ± 2.08 | 58.41 ± 2.76 | 87.58 ± 2.86 | `[93.42, 85.92, 60.00, 36.65, 16.00]` | 2,405 | 203.4 | 0.0 |
| GA-tuned LNN | 55.07 ± 5.45 | 61.32 ± 8.36 | **89.78 ± 2.36** | `[96.10, 87.39, 53.68, 41.36, 28.00]` | 21,131 | 226.0 | 316.1 |
| Stage 4: Full Pipeline | 53.92 ± 3.58 | 61.12 ± 8.57 | 88.28 ± 2.02 | `[95.14, 85.13, 51.58, 37.70, 36.00]` | 98,248 | 251.0 | 359.8 |

### ECG5000 Paired Macro F1 Differences (from `results/ecg5000_paired_diffs.csv`)

*Note: Test sets are drawn independently per seed from the same 5,000-sample pool and therefore overlap across seeds, so the 95% t-CIs below are approximate.*

| Comparison (A − B) | Per-Seed Diffs (pp, seeds 0–4) | Mean ± Std (pp) | Approx. 95% t-CI (pp) | Conclusion |
|---|---|---:|---:|---|
| **Logistic Regression vs Small 1D-CNN** | `[+2.72, +4.82, +11.72, +4.04, +2.99]` | **+5.26 ± 3.71** | **+0.65 to +9.86** | Clearly better |
| **Logistic Regression vs Plain LNN** | `[-0.43, +3.25, +5.36, +6.95, +5.26]` | **+4.08 ± 2.84** | **+0.55 to +7.61** | Clearly better |
| Logistic Regression vs Stage 4 | `[+6.07, +0.31, +5.07, +3.45, -1.81]` | +2.62 ± 3.30 | -1.48 to +6.72 | Not conclusive |
| Logistic Regression vs GA-tuned LNN | `[-3.06, +2.84, +1.22, -1.24, +7.54]` | +1.46 ± 4.08 | -3.61 to +6.53 | Not conclusive |
| Stage 4 vs GA-tuned LNN | `[-9.13, +2.53, -3.85, -4.69, +9.35]` | -1.16 ± 7.20 | -10.10 to +7.78 | Not conclusive |
| Stage 4 vs Plain LNN | `[-6.50, +2.94, +0.29, +3.50, +7.07]` | +1.46 ± 5.07 | -4.83 to +7.75 | Not conclusive |
| GA-tuned LNN vs Plain LNN | `[+2.63, +0.41, +4.14, +8.19, -2.27]` | +2.62 ± 3.94 | -2.28 to +7.52 | Not conclusive |
| Plain LNN vs Small 1D-CNN | `[+3.15, +1.56, +6.36, -2.92, -2.27]` | +1.18 ± 3.86 | -3.61 to +5.97 | Not conclusive |

### Honest ECG5000 Takeaways & Limitations
1. **Headline:** Balanced Logistic Regression (`705` params, `0.9s` train time) **had the highest average macro F1 (`56.53 ± 2.88%`) and balanced accuracy (`64.23 ± 3.92%`), and clearly beat only the Plain LNN and Small 1D-CNN**. Its leads over Stage 4 (`+2.62` pp, CI `-1.48` to `+6.72`) and GA-tuned LNN (`+1.46` pp, CI `-3.61` to `+6.53`) are not statistically conclusive, and GA-tuned LNN had slightly higher raw accuracy (`89.78%` vs `89.16%`).
2. **Stage 4 vs GA-tuned LNN:** Stage 4 (`53.92 ± 3.58%`, ~98K mean trainable params, `611s` mean total compute/seed) did not show a gain over GA-tuned LNN (`55.07 ± 5.45%`, paired diff `-1.16 ± 7.20` pp, CI `-10.10` to `+7.78`).
3. **Training curves & overfitting:** In `results/ecg5000_epoch_logs.csv`, Stage 4 showed **overfitting on seeds 2 and 3** (validation loss rose after the best epoch: `1.09 → 1.24` on seed 2, `1.03 → 1.21` on seed 3). Early stopping on noisy `val_macro_f1` also halted some neural runs early (e.g., GA-tuned LNN on seed 4 stopped at epoch 9 with `best_ep=1`; Stage 4 on seed 0 stopped at epoch 11).
4. **Rarest class (`c4`) caution:** There are only `24` unique `c4` samples in the entire dataset, so the `25` summed test cases across 5 seeds include repeats. Although Stage 4 caught `9/25` (`36.0%` recall), only **9 of its 157 `c4` predictions (~5.7%) were correct** — so it should not be described as "best" at `c4`.
5. **Overlapping test splits & missing Seed 0 epoch logs:** Because each seed draws a 60/20/20 split from the same 5,000-sample pool, test sets overlap across seeds and the paired 95% t-CIs are approximate. Seed 0 was reused verbatim from the timing run and therefore has no per-epoch loss curves in `results/ecg5000_epoch_logs.csv`.

Raw ECG5000 artifacts:
- `results/ecg5000_per_seed.csv` (all 5 seeds, per-class recall, confusion matrices, configs)
- `results/ecg5000_summary.csv`
- `results/ecg5000_paired_diffs.csv`
- `results/ecg5000_ga_summary.csv` (both GAs per seed)
- `results/ecg5000_epoch_logs.csv` (per-epoch train loss, val loss, val macro F1 for seeds 1–4; seed 0 was reused verbatim from the timing run before epoch logging was added)

## Files

```
data.py            synthetic multivariate time-series dataset generator
kan.py             Kolmogorov-Arnold Network layer (RBF-approximated splines)
node.py            Neural ODE block (torchdiffeq), MLP or KAN dynamics
lnn.py             Liquid Time-Constant inspired Liquid Neural Network
reservoir.py       Leaky Echo State Network / Reservoir Computing readout layer
hybrids.py         Hybrid1 / Hybrid2 / BestPipeline architectures
ga_optimize.py     Genetic Algorithm hyperparameter search (from scratch)
train_utils.py     shared train/eval loop + val-accuracy/loss checkpointing
main.py            single-run end-to-end demo script
verify_suite.py    frozen 5-seed, equal-epoch verification & ablation suite (2,400-sample test)
ecg5000_benchmark.py frozen 5-seed, 60/20/20 ECG5000 benchmark (5 models + nested GA)
results/           raw CSVs and GA config logs (older single-run outputs archived in results/archive_initial_single_run/)
```

## How to Run

```bash
pip install -r requirements.txt

# Quick single-run demo (180-sample test split, varying stage epochs)
python main.py

# Full frozen 5-seed synthetic verification & ablation suite (2,400-sample fresh test, 45 epochs)
python verify_suite.py

# Real-world ECG5000 benchmark (auto-downloads raw files into datasets/ECG5000/ if missing)
# Test 1 seed first (~18 min on CPU):
python ecg5000_benchmark.py --seeds 0
# Run all 5 seeds (~1.5–2 hrs on CPU):
python ecg5000_benchmark.py --seeds 0 1 2 3 4
```

Raw verification artifacts are saved to:
- `results/verification_per_seed.csv`
- `results/verification_summary.csv`
- `results/verification_paired_diffs.csv`
- `results/verification_ga_configs.txt`

## Using a Real Dataset

Replace the body of `generate_dataset()` in `data.py` so it returns:
- `X`: shape `(N, T, F)` — `N` samples, `T` timesteps, `F` features
- `y`: shape `(N,)` — integer class labels
