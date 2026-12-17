"""
reservoir.py
------------
Reservoir Computing / Echo State Network (ESN) readout.

Core idea: a large, FIXED, randomly-connected recurrent "reservoir" projects
input into a high-dimensional nonlinear feature space. Only the final linear
READOUT layer is trained (via ridge regression or a linear layer + SGD).
This is extremely cheap to train and often surprisingly effective as a
final decision layer on top of a richer upstream representation.

In our "Best Pipeline" stage, we use the reservoir as the FINAL readout on
top of the GA-optimized LNN + KAN-ODE features, instead of a plain linear
classifier head. The randomly-fixed high-dim projection acts as a form of
implicit regularization, which is what typically improves generalization
over a plain trained linear head.
"""

import math
import torch
import torch.nn as nn


class ReservoirReadout(nn.Module):
    def __init__(self, input_dim, reservoir_dim=256, n_classes=3,
                 spectral_radius=0.9, leak_rate=0.5, input_scale=1.0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        # Fixed random input-to-reservoir weights (never trained),
        # scaled by 1/sqrt(input_dim) to avoid saturating tanh.
        W_in = (torch.rand(reservoir_dim, input_dim, generator=g) - 0.5) * 2.0
        W_in = W_in * (input_scale / math.sqrt(input_dim))
        self.register_buffer("W_in", W_in)

        # Fixed random reservoir-to-reservoir weights, rescaled to a target
        # spectral radius for the echo-state property (stability).
        W_res = (torch.rand(reservoir_dim, reservoir_dim, generator=g) - 0.5) * 2.0
        eigvals = torch.linalg.eigvals(W_res).abs()
        W_res = W_res * (spectral_radius / eigvals.max())
        self.register_buffer("W_res", W_res)

        self.reservoir_dim = reservoir_dim
        self.leak_rate = leak_rate
        self.norm = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(0.1)

        # Classic ESN readout: concatenates upstream features [x; state]
        # so the fixed high-dim reservoir strictly enriches the representation.
        self.readout = nn.Linear(input_dim + reservoir_dim, n_classes)

    def forward(self, x):
        # x: (batch, input_dim) -- upstream representation from LNN + KAN-ODE.
        # Run a few leaky echo-state iterations to project into high-dim space.
        x_norm = self.norm(x)
        batch_size = x_norm.shape[0]
        state = torch.zeros(batch_size, self.reservoir_dim, device=x.device)
        drive = x_norm @ self.W_in.T
        for _ in range(3):
            update = torch.tanh(drive + state @ self.W_res.T)
            state = (1.0 - self.leak_rate) * state + self.leak_rate * update
        features = torch.cat([x_norm, state], dim=-1)
        return self.readout(self.dropout(features))


if __name__ == "__main__":
    r = ReservoirReadout(input_dim=32, reservoir_dim=128, n_classes=3)
    x = torch.randn(8, 32)
    out = r(x)
    print("Reservoir readout output shape:", out.shape)
