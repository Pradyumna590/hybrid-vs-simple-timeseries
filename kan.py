"""
kan.py
------
Minimal, dependency-free implementation of a Kolmogorov-Arnold Network (KAN)
layer, based on the "efficient-kan" formulation: instead of a fixed
activation on each node (like ReLU in an MLP), KAN puts a LEARNABLE
univariate spline function on every EDGE of the network.

We approximate the spline with a small set of basis functions (B-spline-like
radial basis functions) for speed and simplicity, which is the standard
efficient-KAN trick that avoids slow symbolic spline libraries.

Reference idea: Liu et al., "KAN: Kolmogorov-Arnold Networks" (2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLayer(nn.Module):
    def __init__(self, in_features, out_features, grid_size=8, spline_order=3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size

        # base (linear) path -- helps optimization stability, standard trick
        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)

        # spline path: learnable coefficients per (in, out) edge over grid_size basis functions
        self.spline_weight = nn.Parameter(
            torch.randn(out_features, in_features, grid_size) * 0.1
        )

        # fixed RBF centers spanning the expected input range [-3, 3] (data is normalized)
        centers = torch.linspace(-3, 3, grid_size)
        self.register_buffer("centers", centers)
        self.sigma = 6.0 / grid_size  # width of each RBF bump

    def b_splines(self, x):
        # x: (batch, in_features) -> (batch, in_features, grid_size)
        x = x.unsqueeze(-1)  # (batch, in, 1)
        c = self.centers.view(1, 1, -1)  # (1, 1, grid)
        return torch.exp(-((x - c) ** 2) / (2 * self.sigma ** 2))

    def forward(self, x):
        # x: (batch, in_features)
        base_out = F.linear(F.silu(x), self.base_weight)  # (batch, out)

        basis = self.b_splines(x)  # (batch, in, grid)
        # einsum: combine basis activations with per-edge spline coefficients
        spline_out = torch.einsum("big,oig->bo", basis, self.spline_weight)

        return base_out + spline_out


class KAN(nn.Module):
    """Stack of KAN layers, drop-in replacement for an MLP."""

    def __init__(self, layer_sizes, grid_size=8):
        super().__init__()
        self.layers = nn.ModuleList([
            KANLayer(layer_sizes[i], layer_sizes[i + 1], grid_size=grid_size)
            for i in range(len(layer_sizes) - 1)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


if __name__ == "__main__":
    kan = KAN([6, 32, 3])
    x = torch.randn(16, 6)
    out = kan(x)
    print("KAN output shape:", out.shape)
