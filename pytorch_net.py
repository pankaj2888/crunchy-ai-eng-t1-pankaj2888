"""Identical PyTorch MLP initialized from the exact weights of NumPyMLP."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from numpy_net import NumPyMLP


class PyTorchMLP(nn.Module):
    """Multi-layer perceptron matching NumPyMLP layer dimensions and activations."""

    def __init__(
        self,
        layer_dims: list[int],
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if len(layer_dims) < 4:
            raise ValueError("Expected at least 2 hidden layers (4 entries in layer_dims).")

        layers: list[nn.Module] = []
        self.linear_layers: list[nn.Linear] = []

        for idx in range(len(layer_dims) - 1):
            linear = nn.Linear(layer_dims[idx], layer_dims[idx + 1], dtype=dtype)
            self.linear_layers.append(linear)
            layers.append(linear)
            if idx < len(layer_dims) - 2:
                layers.append(nn.Tanh())

        self.net = nn.Sequential(*layers)

    def copy_weights_from(self, numpy_model: NumPyMLP) -> None:
        """Copy initial weights and biases from a NumPyMLP instance."""
        if len(self.linear_layers) != numpy_model.num_layers:
            raise ValueError("Layer count mismatch between PyTorchMLP and NumPyMLP.")

        with torch.no_grad():
            for linear, w_np, b_np in zip(
                self.linear_layers, numpy_model.weights, numpy_model.biases
            ):
                # nn.Linear computes x @ W.T + b, so transpose NumPy W (in, out) -> (out, in)
                linear.weight.copy_(torch.from_numpy(w_np.T.copy()).to(linear.weight.dtype))
                linear.bias.copy_(torch.from_numpy(b_np.copy()).to(linear.bias.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits."""
        return self.net(x)
