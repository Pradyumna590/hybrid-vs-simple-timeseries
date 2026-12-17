"""
data.py
-------
Generates a synthetic multivariate time-series classification dataset.

Why synthetic data?
- Fully reproducible, no external downloads needed (works offline).
- Lets you swap in any real dataset later (ECG, sensor, IoT, financial)
  by replacing `generate_dataset()` with a loader that returns the same
  shapes: X -> (N, T, F), y -> (N,)

To use a REAL dataset instead, just replace the body of generate_dataset()
with e.g. pandas.read_csv(...) reshaped into (N, T, F) windows.
"""

import numpy as np
import torch
from sklearn.model_selection import train_test_split


def generate_dataset(n_samples=1200, seq_len=40, n_features=6, n_classes=3, seed=42,
                      noise_std=0.32, freq_step=0.5, phase_step=np.pi / 5):
    """
    Creates n_classes distinct signal patterns (sine mixtures with different
    frequencies/phases/noise) so the classification task is learnable but
    not trivial. Each class has a different underlying dynamical signature,
    which is exactly the kind of structure ODE / liquid / KAN models are
    good at picking up on.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, seq_len)

    X = np.zeros((n_samples, seq_len, n_features), dtype=np.float32)
    y = np.zeros((n_samples,), dtype=np.int64)

    samples_per_class = n_samples // n_classes
    idx = 0
    for c in range(n_classes):
        base_freq = 1.0 + c * freq_step
        base_phase = c * phase_step
        for _ in range(samples_per_class):
            for f in range(n_features):
                freq = base_freq + 0.1 * f + rng.normal(0, 0.08)
                phase = base_phase + rng.normal(0, 0.35)
                amp = 1.0 + 0.3 * rng.normal()
                signal = amp * np.sin(freq * t + phase)
                noise = rng.normal(0, noise_std, size=seq_len)
                X[idx, :, f] = signal + noise
            y[idx] = c
            idx += 1

    # handle rounding remainder
    while idx < n_samples:
        c = rng.integers(0, n_classes)
        base_freq = 1.0 + c * freq_step
        base_phase = c * phase_step
        for f in range(n_features):
            freq = base_freq + 0.1 * f + rng.normal(0, 0.08)
            phase = base_phase + rng.normal(0, 0.35)
            amp = 1.0 + 0.3 * rng.normal()
            signal = amp * np.sin(freq * t + phase)
            noise = rng.normal(0, noise_std, size=seq_len)
            X[idx, :, f] = signal + noise
        y[idx] = c
        idx += 1

    # shuffle
    perm = rng.permutation(n_samples)
    X, y = X[perm], y[perm]

    # normalize per-feature
    mean = X.mean(axis=(0, 1), keepdims=True)
    std = X.std(axis=(0, 1), keepdims=True) + 1e-8
    X = (X - mean) / std

    return X, y


def get_dataloaders(batch_size=32, seq_len=40, n_features=6, n_classes=3, seed=42,
                     noise_std=0.32, freq_step=0.5, phase_step=np.pi / 5):
    X, y = generate_dataset(seq_len=seq_len, n_features=n_features,
                             n_classes=n_classes, seed=seed,
                             noise_std=noise_std, freq_step=freq_step,
                             phase_step=phase_step)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp)

    def to_loader(X, y, shuffle):
        ds = torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long))
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return (to_loader(X_train, y_train, True),
            to_loader(X_val, y_val, False),
            to_loader(X_test, y_test, False),
            n_features, n_classes)


if __name__ == "__main__":
    X, y = generate_dataset()
    print("X shape:", X.shape, "y shape:", y.shape)
    print("class distribution:", np.bincount(y))
