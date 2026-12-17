"""
hybrids.py
----------
Defines the hybrid architectures for each stage of the project, matching
the whiteboard-style pipeline:

  Stage 0: baselines            -> KAN alone / NeuralODE(MLP) alone / LNN alone
  Stage 1: Hybrid 1             -> KAN + Neural ODE  (KAN as the ODE dynamics fn)
  Stage 2: Hybrid 2             -> LNN front-end + (KAN + Neural ODE)
  Stage 3: Hybrid 3 (GA)        -> same architecture as Hybrid 2, but its
                                    hyperparameters are chosen by a GA
                                    (see ga_optimize.py)
  Stage 4: Best Pipeline        -> GA-optimized Hybrid 2 + Reservoir readout
                                    (replacing the plain linear head)
"""

import torch
import torch.nn as nn

from kan import KAN
from node import NeuralODEBlock
from lnn import LiquidNeuralNetwork
from reservoir import ReservoirReadout


class Hybrid1_KAN_NODE(nn.Module):
    """Stage 1: KAN + Neural ODE.
    Improvement over baseline: KAN dynamics give the ODE integrator a more
    expressive derivative function than a plain MLP -> better function
    approximation inside the continuous-time block."""

    def __init__(self, in_dim, hidden_dim, n_classes, grid_size=8, solver="rk4"):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.ode_block = NeuralODEBlock(hidden_dim, dynamics="kan",
                                         grid_size=grid_size, solver=solver)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        x = x.mean(dim=1)          # simple temporal aggregation
        h0 = self.input_proj(x)
        hT = self.ode_block(h0)
        return self.classifier(hT)


class Hybrid2_LNN_KAN_NODE(nn.Module):
    """Stage 2: LNN front-end -> KAN + Neural ODE.
    Improvement: LNN processes the RAW sequence and captures adaptive,
    input-dependent short-term temporal dynamics (something the mean-pooled
    Hybrid 1 completely throws away). Its output hidden state is then fed
    into the KAN-ODE block for continuous, longer-range refinement."""

    def __init__(self, in_dim, hidden_dim, n_classes, grid_size=8,
                 solver="rk4", lnn_dt=0.1):
        super().__init__()
        self.lnn = LiquidNeuralNetwork(in_dim, hidden_dim, dt=lnn_dt)
        self.ode_block = NeuralODEBlock(hidden_dim, dynamics="kan",
                                         grid_size=grid_size, solver=solver)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        h_lnn = self.lnn(x)         # (batch, hidden_dim) -- adaptive temporal features
        hT = self.ode_block(h_lnn)  # continuous refinement
        return self.classifier(hT)


class BestPipeline(nn.Module):
    """Stage 4: GA-optimized (LNN + KAN-ODE) + Reservoir readout.
    Improvement: the plain linear classifier head is replaced with a fixed
    random high-dimensional reservoir + trained linear readout, which adds
    implicit regularization and typically improves generalization on top of
    an already-strong upstream representation."""

    def __init__(self, in_dim, hidden_dim, n_classes, grid_size=8,
                 solver="rk4", lnn_dt=0.1, reservoir_dim=256):
        super().__init__()
        self.lnn = LiquidNeuralNetwork(in_dim, hidden_dim, dt=lnn_dt)
        self.ode_block = NeuralODEBlock(hidden_dim, dynamics="kan",
                                         grid_size=grid_size, solver=solver)
        self.readout = ReservoirReadout(hidden_dim, reservoir_dim=reservoir_dim,
                                         n_classes=n_classes)

    def forward(self, x):
        h_lnn = self.lnn(x)
        hT = self.ode_block(h_lnn)
        return self.readout(hT)


if __name__ == "__main__":
    x = torch.randn(8, 40, 6)

    m1 = Hybrid1_KAN_NODE(6, 32, 3)
    print("Hybrid1 out:", m1(x).shape)

    m2 = Hybrid2_LNN_KAN_NODE(6, 32, 3)
    print("Hybrid2 out:", m2(x).shape)

    m4 = BestPipeline(6, 32, 3)
    print("BestPipeline out:", m4(x).shape)
