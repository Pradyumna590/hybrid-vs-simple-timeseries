"""
node.py
-------
Neural ODE block. Instead of stacking discrete layers, we define a
continuous dynamics function f(h, t) and let an ODE solver (via
torchdiffeq) integrate it from t=0 to t=1. The final integrated state
is used as the "processed" hidden representation.

Two variants of the dynamics function f are supported:
- "mlp": standard MLP dynamics (baseline Neural ODE)
- "kan": KAN dynamics (this is Hybrid 1 -- KAN + Neural ODE)
"""

import torch
import torch.nn as nn
from torchdiffeq import odeint

from kan import KAN


class MLPDynamics(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t, h):
        return self.net(h)


class KANDynamics(nn.Module):
    """Replaces the MLP dynamics function with a KAN -- this is the core
    idea of Hybrid 1: KAN gives the ODE's derivative function a more
    expressive, learnable-activation approximator than a fixed-activation MLP."""

    def __init__(self, hidden_dim, grid_size=8):
        super().__init__()
        self.kan = KAN([hidden_dim, hidden_dim, hidden_dim], grid_size=grid_size)

    def forward(self, t, h):
        return self.kan(h)


class NeuralODEBlock(nn.Module):
    def __init__(self, hidden_dim, dynamics="mlp", grid_size=8, solver="rk4"):
        super().__init__()
        if dynamics == "kan":
            self.odefunc = KANDynamics(hidden_dim, grid_size=grid_size)
        else:
            self.odefunc = MLPDynamics(hidden_dim)
        self.solver = solver
        self.integration_time = torch.tensor([0.0, 1.0])

    def forward(self, h0):
        t = self.integration_time.to(h0.device)
        out = odeint(self.odefunc, h0, t, method=self.solver)
        return out[-1]  # state at t=1


class NeuralODEClassifier(nn.Module):
    """Standalone baseline: input projection -> Neural ODE -> classifier head."""

    def __init__(self, in_dim, hidden_dim, n_classes, dynamics="mlp", grid_size=8):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.ode_block = NeuralODEBlock(hidden_dim, dynamics=dynamics, grid_size=grid_size)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        # x: (batch, seq_len, features) -> flatten temporal mean as a simple
        # aggregation so the ODE operates on a fixed-size state vector
        x = x.mean(dim=1)  # (batch, features)
        h0 = self.input_proj(x)
        hT = self.ode_block(h0)
        return self.classifier(hT)


if __name__ == "__main__":
    model = NeuralODEClassifier(in_dim=6, hidden_dim=32, n_classes=3, dynamics="kan")
    x = torch.randn(8, 40, 6)
    out = model(x)
    print("NeuralODE(KAN) output shape:", out.shape)
