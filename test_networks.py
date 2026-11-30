"""Unit tests verifying NumPyMLP manual backprop and PyTorchMLP equivalence."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

from grad_check import run_gradient_check
from numpy_net import NumPyMLP, softmax_cross_entropy
from pytorch_net import PyTorchMLP


class TestNetworks(unittest.TestCase):
    def test_finite_difference_gradients(self) -> None:
        results = run_gradient_check(layer_dims=[6, 10, 8, 3], eps=1e-6, seed=99, tol=1e-7)
        for name, metrics in results.items():
            self.assertLess(metrics["rel_err"], 1e-7, msg=f"Failed gradient check for {name}")

    def test_numpy_pytorch_forward_backward_match(self) -> None:
        dims = [10, 16, 12, 4]
        rng = np.random.default_rng(11)
        x = rng.normal(size=(16, 10)).astype(np.float64)
        y = rng.integers(0, 4, size=(16,))

        np_net = NumPyMLP(dims, seed=11, dtype=np.float64)
        pt_net = PyTorchMLP(dims, dtype=torch.float64)
        pt_net.copy_weights_from(np_net)

        logits_np = np_net.forward(x)
        loss_np, dlogits_np = softmax_cross_entropy(logits_np, y)
        dw_np, db_np = np_net.backward(dlogits_np)

        pt_net.zero_grad(set_to_none=True)
        logits_pt = pt_net(torch.from_numpy(x))
        loss_pt = nn.CrossEntropyLoss()(logits_pt, torch.from_numpy(y).long())
        loss_pt.backward()

        self.assertLess(np.max(np.abs(logits_np - logits_pt.detach().numpy())), 1e-12)
        self.assertLess(abs(loss_np - float(loss_pt.item())), 1e-12)

        for idx, linear in enumerate(pt_net.linear_layers):
            self.assertLess(
                np.max(np.abs(dw_np[idx] - linear.weight.grad.detach().numpy().T)), 1e-12
            )
            self.assertLess(
                np.max(np.abs(db_np[idx] - linear.bias.grad.detach().numpy())), 1e-12
            )


if __name__ == "__main__":
    unittest.main()
