"""Numerical gradient verification via central finite differences."""

from __future__ import annotations

import numpy as np

from numpy_net import NumPyMLP, softmax_cross_entropy


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """Compute symmetric relative L2 error between two arrays."""
    num = float(np.linalg.norm(a - b))
    den = float(np.linalg.norm(a) + np.linalg.norm(b))
    if den == 0.0:
        return 0.0
    return num / den


def run_gradient_check(
    layer_dims: list[int] | None = None,
    eps: float = 1e-6,
    seed: int = 123,
    tol: float = 1e-7,
) -> dict[str, dict[str, float]]:
    """
    Verify NumPyMLP manual backprop gradients against central finite differences.

    Returns:
        Dictionary keyed by parameter name (W1, b1, ...) containing max_abs_err and rel_err.
    """
    if layer_dims is None:
        layer_dims = [8, 12, 6, 4]

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5, layer_dims[0])).astype(np.float64)
    y = rng.integers(0, layer_dims[-1], size=(5,))

    model = NumPyMLP(layer_dims, seed=seed, dtype=np.float64)
    logits = model.forward(x)
    _, dlogits = softmax_cross_entropy(logits, y)
    dweights, dbiases = model.backward(dlogits)

    results: dict[str, dict[str, float]] = {}

    for layer_idx in range(model.num_layers):
        for param_kind, param_arr, grad_arr in [
            ("W", model.weights[layer_idx], dweights[layer_idx]),
            ("b", model.biases[layer_idx], dbiases[layer_idx]),
        ]:
            num_grad = np.zeros_like(param_arr)
            it = np.nditer(param_arr, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(param_arr[idx])

                param_arr[idx] = orig + eps
                loss_plus, _ = softmax_cross_entropy(model.forward(x), y)

                param_arr[idx] = orig - eps
                loss_minus, _ = softmax_cross_entropy(model.forward(x), y)

                param_arr[idx] = orig
                num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
                it.iternext()

            key = f"{param_kind}{layer_idx + 1}"
            max_abs = float(np.max(np.abs(grad_arr - num_grad)))
            rel_err = relative_error(grad_arr, num_grad)
            results[key] = {"max_abs_err": max_abs, "rel_err": rel_err}

            if rel_err >= tol:
                raise AssertionError(
                    f"Gradient check failed for {key}: rel_err={rel_err:.3e} >= tol={tol:.1e}"
                )

    return results


def main() -> None:
    results = run_gradient_check()
    print("=== Finite-Difference Gradient Check (eps=1e-6, float64) ===")
    for name, metrics in results.items():
        print(
            f"  {name:>3s} | max_abs_err = {metrics['max_abs_err']:.3e} | "
            f"rel_err = {metrics['rel_err']:.3e} | PASS"
        )


if __name__ == "__main__":
    main()
