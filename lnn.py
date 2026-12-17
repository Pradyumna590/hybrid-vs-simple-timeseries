"""
lnn.py
------
Liquid Neural Network (LNN), inspired by Liquid Time-Constant (LTC) networks
(Hasani et al., 2020 -- the "MIT self-driving car neural network" work).

Core idea: instead of a fixed recurrence h_t = f(h_{t-1}, x_t), each neuron
has a LEARNABLE, INPUT-DEPENDENT time constant tau, so the network updates
itself at a different "speed" depending on the input:

    dh/dt = -h / tau(x, h)  +  f(x, h) / tau(x, h)

This makes the network adapt its dynamics on the fly, which is why liquid
networks are good for streaming / adaptive / continuously-changing inputs.

We implement a discretized (Euler-integrated) version, which is the
standard practical simplification used in most LNN implementations.
"""

import torch
import torch.nn as nn


class LiquidCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, dt=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dt = dt

        self.input_map = nn.Linear(input_dim, hidden_dim)
        self.recurrent_map = nn.Linear(hidden_dim, hidden_dim)

        # tau_head predicts a per-neuron, input-dependent time constant
        self.tau_head = nn.Linear(input_dim + hidden_dim, hidden_dim)

        # base (leak) time constant, learnable, keeps tau positive & stable
        self.tau_base = nn.Parameter(torch.ones(hidden_dim) * 1.0)

    def forward(self, x_t, h_prev):
        combined = torch.cat([x_t, h_prev], dim=-1)
        tau = self.tau_base.abs() + torch.nn.functional.softplus(self.tau_head(combined))

        f = torch.tanh(self.input_map(x_t) + self.recurrent_map(h_prev))

        # Euler-discretized liquid time-constant update
        dh = (self.dt / tau) * (-h_prev + f)
        h_new = h_prev + dh
        return h_new


class LiquidNeuralNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, dt=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = LiquidCell(input_dim, hidden_dim, dt=dt)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape
        h = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)
        return h  # final adapted hidden state, (batch, hidden_dim)


class LNNClassifier(nn.Module):
    """Standalone baseline: LNN -> classifier head."""

    def __init__(self, in_dim, hidden_dim, n_classes, dt=0.1):
        super().__init__()
        self.lnn = LiquidNeuralNetwork(in_dim, hidden_dim, dt=dt)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        h = self.lnn(x)
        return self.classifier(h)


if __name__ == "__main__":
    model = LNNClassifier(in_dim=6, hidden_dim=32, n_classes=3)
    x = torch.randn(8, 40, 6)
    out = model(x)
    print("LNN output shape:", out.shape)
