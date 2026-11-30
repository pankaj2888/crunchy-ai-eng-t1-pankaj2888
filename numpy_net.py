"""Pure NumPy implementation of a multi-layer perceptron (no autograd)."""

from __future__ import annotations

import numpy as np


def tanh(z: np.ndarray) -> np.ndarray:
    """Element-wise hyperbolic tangent activation."""
    return np.tanh(z)


def tanh_backward(da: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Gradient of loss w.r.t. pre-activation z given dL/da and cached z."""
    a = np.tanh(z)
    return da * (1.0 - a * a)


def softmax_cross_entropy(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Numerically stable Softmax + Cross-Entropy loss and gradient w.r.t. logits.

    Args:
        logits: Array of shape (batch_size, num_classes).
        targets: Integer class indices of shape (batch_size,).

    Returns:
        loss: Scalar mean cross-entropy loss.
        dlogits: Gradient dL/dlogits of shape (batch_size, num_classes).
    """
    batch_size = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    correct_probs = probs[np.arange(batch_size), targets]
    loss = float(-np.mean(np.log(np.clip(correct_probs, 1e-15, None))))

    dlogits = probs.copy()
    dlogits[np.arange(batch_size), targets] -= 1.0
    dlogits /= batch_size
    return loss, dlogits


class NumPyMLP:
    """
    Multi-layer perceptron with Tanh hidden activations and linear output logits.

    Architecture: input_dim -> hidden_dims[0] -> ... -> hidden_dims[-1] -> output_dim.
    """

    def __init__(
        self,
        layer_dims: list[int],
        seed: int = 42,
        dtype: np.dtype = np.float64,
    ) -> None:
        if len(layer_dims) < 4:
            raise ValueError("Expected at least 2 hidden layers (4 entries in layer_dims).")
        self.layer_dims = list(layer_dims)
        self.dtype = dtype
        self.num_layers = len(layer_dims) - 1

        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []

        for idx in range(self.num_layers):
            in_dim = layer_dims[idx]
            out_dim = layer_dims[idx + 1]
            # Xavier / Glorot uniform initialization suited for tanh
            limit = np.sqrt(6.0 / (in_dim + out_dim))
            w = rng.uniform(-limit, limit, size=(in_dim, out_dim)).astype(dtype)
            b = np.zeros(out_dim, dtype=dtype)
            self.weights.append(w)
            self.biases.append(b)

        self._cache: list[tuple[np.ndarray, np.ndarray | None]] = []

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run forward pass and cache activations/pre-activations for backprop."""
        a = np.asarray(x, dtype=self.dtype)
        self._cache = []

        for idx in range(self.num_layers):
            z = a @ self.weights[idx] + self.biases[idx]
            is_hidden = idx < self.num_layers - 1
            if is_hidden:
                self._cache.append((a, z))
                a = tanh(z)
            else:
                self._cache.append((a, None))
                a = z

        return a

    def backward(self, dlogits: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Compute parameter gradients via manual backpropagation.

        Returns:
            dweights: List of dL/dW matching self.weights shapes.
            dbiases: List of dL/db matching self.biases shapes.
        """
        dweights: list[np.ndarray] = [np.empty_like(w) for w in self.weights]
        dbiases: list[np.ndarray] = [np.empty_like(b) for b in self.biases]

        grad = dlogits
        for idx in range(self.num_layers - 1, -1, -1):
            a_prev, z_cached = self._cache[idx]
            if z_cached is not None:
                grad = tanh_backward(grad, z_cached)

            dweights[idx] = a_prev.T @ grad
            dbiases[idx] = np.sum(grad, axis=0)

            if idx > 0:
                grad = grad @ self.weights[idx].T

        return dweights, dbiases

    def step_sgd(
        self,
        dweights: list[np.ndarray],
        dbiases: list[np.ndarray],
        lr: float,
    ) -> None:
        """Apply one vanilla SGD parameter update in place."""
        for idx in range(self.num_layers):
            self.weights[idx] -= lr * dweights[idx]
            self.biases[idx] -= lr * dbiases[idx]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return argmax class predictions without mutating training state."""
        logits = self.forward(x)
        return np.argmax(logits, axis=1)
