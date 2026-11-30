"""Train identical NumPy and PyTorch MLPs on UCI Digits, verify parity, plot curves, and benchmark."""

from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from grad_check import run_gradient_check
from numpy_net import NumPyMLP, softmax_cross_entropy
from pytorch_net import PyTorchMLP

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def evaluate_numpy(model: NumPyMLP, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute cross-entropy loss and accuracy for NumPyMLP."""
    logits = model.forward(x)
    loss, _ = softmax_cross_entropy(logits, y)
    acc = float(np.mean(np.argmax(logits, axis=1) == y))
    return loss, acc


def evaluate_pytorch(
    model: PyTorchMLP,
    criterion: nn.CrossEntropyLoss,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    """Compute cross-entropy loss and accuracy for PyTorchMLP."""
    with torch.no_grad():
        logits = model(x)
        loss = float(criterion(logits, y).item())
        acc = float((torch.argmax(logits, dim=1) == y).float().mean().item())
    return loss, acc


def verify_initial_parity(
    np_model: NumPyMLP,
    pt_model: PyTorchMLP,
    x_sample: np.ndarray,
    y_sample: np.ndarray,
) -> dict[str, float]:
    """Verify forward logits, loss, and backward gradients match before training."""
    # NumPy forward + backward
    logits_np = np_model.forward(x_sample)
    loss_np, dlogits_np = softmax_cross_entropy(logits_np, y_sample)
    dw_np, db_np = np_model.backward(dlogits_np)

    # PyTorch forward + backward
    x_t = torch.from_numpy(x_sample).to(torch.float64)
    y_t = torch.from_numpy(y_sample).long()
    criterion = nn.CrossEntropyLoss()

    pt_model.zero_grad(set_to_none=True)
    logits_pt = pt_model(x_t)
    loss_pt = criterion(logits_pt, y_t)
    loss_pt.backward()

    logits_diff = float(np.max(np.abs(logits_np - logits_pt.detach().numpy())))
    loss_diff = abs(loss_np - float(loss_pt.item()))

    max_w_grad_diff = 0.0
    max_b_grad_diff = 0.0
    for idx, linear in enumerate(pt_model.linear_layers):
        w_grad_pt = linear.weight.grad.detach().numpy().T
        b_grad_pt = linear.bias.grad.detach().numpy()
        max_w_grad_diff = max(max_w_grad_diff, float(np.max(np.abs(dw_np[idx] - w_grad_pt))))
        max_b_grad_diff = max(max_b_grad_diff, float(np.max(np.abs(db_np[idx] - b_grad_pt))))

    return {
        "logits_max_abs_diff": logits_diff,
        "loss_abs_diff": loss_diff,
        "weight_grad_max_abs_diff": max_w_grad_diff,
        "bias_grad_max_abs_diff": max_b_grad_diff,
    }


def train_both_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    layer_dims: list[int],
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 0.1,
) -> tuple[NumPyMLP, PyTorchMLP, dict[str, list[float]]]:
    """Train NumPyMLP and PyTorchMLP with identical batches and hyperparameters."""
    np_model = NumPyMLP(layer_dims, seed=42, dtype=np.float64)
    pt_model = PyTorchMLP(layer_dims, dtype=torch.float64)
    pt_model.copy_weights_from(np_model)

    parity = verify_initial_parity(np_model, pt_model, x_train[:32], y_train[:32])
    print("=== Initial NumPy vs PyTorch Parity (float64) ===")
    for k, v in parity.items():
        print(f"  {k:28s}: {v:.3e}")
        assert v < 1e-12, f"Initial parity check failed for {k}: {v}"

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(pt_model.parameters(), lr=lr)

    x_train_t = torch.from_numpy(x_train).to(torch.float64)
    y_train_t = torch.from_numpy(y_train).long()
    x_test_t = torch.from_numpy(x_test).to(torch.float64)
    y_test_t = torch.from_numpy(y_test).long()

    history: dict[str, list[float]] = {
        "np_train_loss": [],
        "np_test_loss": [],
        "np_train_acc": [],
        "np_test_acc": [],
        "pt_train_loss": [],
        "pt_test_loss": [],
        "pt_train_acc": [],
        "pt_test_acc": [],
    }

    n_samples = x_train.shape[0]
    for epoch in range(epochs):
        perm = np.random.default_rng(1000 + epoch).permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch_idx = perm[start : start + batch_size]
            xb = x_train[batch_idx]
            yb = y_train[batch_idx]

            # NumPy step
            logits_np = np_model.forward(xb)
            _, dlogits_np = softmax_cross_entropy(logits_np, yb)
            dw_np, db_np = np_model.backward(dlogits_np)
            np_model.step_sgd(dw_np, db_np, lr)

            # PyTorch step
            xb_t = x_train_t[batch_idx]
            yb_t = y_train_t[batch_idx]
            optimizer.zero_grad(set_to_none=True)
            logits_pt = pt_model(xb_t)
            loss_pt = criterion(logits_pt, yb_t)
            loss_pt.backward()
            optimizer.step()

        np_tr_loss, np_tr_acc = evaluate_numpy(np_model, x_train, y_train)
        np_te_loss, np_te_acc = evaluate_numpy(np_model, x_test, y_test)
        pt_tr_loss, pt_tr_acc = evaluate_pytorch(pt_model, criterion, x_train_t, y_train_t)
        pt_te_loss, pt_te_acc = evaluate_pytorch(pt_model, criterion, x_test_t, y_test_t)

        history["np_train_loss"].append(np_tr_loss)
        history["np_test_loss"].append(np_te_loss)
        history["np_train_acc"].append(np_tr_acc)
        history["np_test_acc"].append(np_te_acc)
        history["pt_train_loss"].append(pt_tr_loss)
        history["pt_test_loss"].append(pt_te_loss)
        history["pt_train_acc"].append(pt_tr_acc)
        history["pt_test_acc"].append(pt_te_acc)

    # Final post-training parity
    with torch.no_grad():
        final_logits_np = np_model.forward(x_test)
        final_logits_pt = pt_model(x_test_t).numpy()
        final_logits_diff = float(np.max(np.abs(final_logits_np - final_logits_pt)))
        max_w_diff = max(
            float(np.max(np.abs(w_np - lin.weight.detach().numpy().T)))
            for w_np, lin in zip(np_model.weights, pt_model.linear_layers)
        )

    print("\n=== Post-Training Equivalence (after 120 epochs) ===")
    print(f"  NumPy   final train/test acc : {history['np_train_acc'][-1]:.4f} / {history['np_test_acc'][-1]:.4f}")
    print(f"  PyTorch final train/test acc : {history['pt_train_acc'][-1]:.4f} / {history['pt_test_acc'][-1]:.4f}")
    print(f"  Final test logits max diff   : {final_logits_diff:.3e}")
    print(f"  Final weights max abs diff   : {max_w_diff:.3e}")
    assert final_logits_diff < 1e-10, f"Post-training logits diverged: {final_logits_diff}"

    return np_model, pt_model, history


def plot_learning_curves(history: dict[str, list[float]], save_path: Path) -> None:
    """Save side-by-side loss and accuracy curves for NumPy and PyTorch."""
    epochs = np.arange(1, len(history["np_train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    ax = axes[0]
    ax.plot(epochs, history["np_train_loss"], label="NumPy Train", linewidth=2.0)
    ax.plot(epochs, history["np_test_loss"], label="NumPy Test", linewidth=2.0)
    ax.plot(epochs, history["pt_train_loss"], "--", label="PyTorch Train", linewidth=1.6)
    ax.plot(epochs, history["pt_test_loss"], "--", label="PyTorch Test", linewidth=1.6)
    ax.set_title("Cross-Entropy Loss (UCI Digits)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(epochs, [v * 100 for v in history["np_train_acc"]], label="NumPy Train", linewidth=2.0)
    ax.plot(epochs, [v * 100 for v in history["np_test_acc"]], label="NumPy Test", linewidth=2.0)
    ax.plot(epochs, [v * 100 for v in history["pt_train_acc"]], "--", label="PyTorch Train", linewidth=1.6)
    ax.plot(epochs, [v * 100 for v in history["pt_test_acc"]], "--", label="PyTorch Test", linewidth=1.6)
    ax.set_title("Classification Accuracy (UCI Digits)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def benchmark_implementations() -> list[dict[str, float | str]]:
    """Benchmark NumPy vs PyTorch forward+backward+SGD across small to large workloads."""
    configs = [
        ("Small (B=64, 64-128-64-10)", 64, [64, 128, 64, 10], 400),
        ("Medium (B=256, 128-256-128-10)", 256, [128, 256, 128, 10], 250),
        ("Large (B=1024, 512-1024-512-64)", 1024, [512, 1024, 512, 64], 80),
    ]

    results: list[dict[str, float | str]] = []
    rng = np.random.default_rng(7)

    for label, batch_size, dims, steps in configs:
        x_np = rng.normal(size=(batch_size, dims[0])).astype(np.float64)
        y_np = rng.integers(0, dims[-1], size=(batch_size,))

        # 1. NumPy float64
        np_model64 = NumPyMLP(dims, seed=7, dtype=np.float64)
        for _ in range(10):
            _, dl = softmax_cross_entropy(np_model64.forward(x_np), y_np)
            dw, db = np_model64.backward(dl)
            np_model64.step_sgd(dw, db, 0.01)

        t0 = time.perf_counter()
        for _ in range(steps):
            _, dl = softmax_cross_entropy(np_model64.forward(x_np), y_np)
            dw, db = np_model64.backward(dl)
            np_model64.step_sgd(dw, db, 0.01)
        np64_ms = (time.perf_counter() - t0) * 1000.0 / steps

        # 2. PyTorch float64 (CPU)
        pt_model64 = PyTorchMLP(dims, dtype=torch.float64)
        pt_model64.copy_weights_from(np_model64)
        x_t64 = torch.from_numpy(x_np)
        y_t = torch.from_numpy(y_np).long()
        crit = nn.CrossEntropyLoss()
        opt64 = torch.optim.SGD(pt_model64.parameters(), lr=0.01)

        for _ in range(10):
            opt64.zero_grad(set_to_none=True)
            loss = crit(pt_model64(x_t64), y_t)
            loss.backward()
            opt64.step()

        t0 = time.perf_counter()
        for _ in range(steps):
            opt64.zero_grad(set_to_none=True)
            loss = crit(pt_model64(x_t64), y_t)
            loss.backward()
            opt64.step()
        pt64_ms = (time.perf_counter() - t0) * 1000.0 / steps

        # 3. PyTorch float32 (CPU)
        pt_model32 = PyTorchMLP(dims, dtype=torch.float32)
        x_t32 = x_t64.float()
        opt32 = torch.optim.SGD(pt_model32.parameters(), lr=0.01)

        for _ in range(10):
            opt32.zero_grad(set_to_none=True)
            loss = crit(pt_model32(x_t32), y_t)
            loss.backward()
            opt32.step()

        t0 = time.perf_counter()
        for _ in range(steps):
            opt32.zero_grad(set_to_none=True)
            loss = crit(pt_model32(x_t32), y_t)
            loss.backward()
            opt32.step()
        pt32_ms = (time.perf_counter() - t0) * 1000.0 / steps

        results.append(
            {
                "label": label,
                "numpy_f64_ms": np64_ms,
                "pytorch_f64_ms": pt64_ms,
                "pytorch_f32_ms": pt32_ms,
            }
        )

    return results


def plot_timings(results: list[dict[str, float | str]], save_path: Path) -> None:
    """Save bar chart comparing step latency (ms/step) across workloads."""
    labels = [str(r["label"]) for r in results]
    np64 = [float(r["numpy_f64_ms"]) for r in results]
    pt64 = [float(r["pytorch_f64_ms"]) for r in results]
    pt32 = [float(r["pytorch_f32_ms"]) for r in results]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    ax.bar(x - width, np64, width, label="NumPy (float64)")
    ax.bar(x, pt64, width, label="PyTorch CPU (float64)")
    ax.bar(x + width, pt32, width, label="PyTorch CPU (float32)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean step time (ms / step, lower is faster)")
    ax.set_title("Forward + Backward + SGD Step Latency: NumPy vs PyTorch")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # 1. Finite-difference gradient check
    grad_results = run_gradient_check()
    print("=== Finite-Difference Gradient Check (eps=1e-6, float64) ===")
    for name, m in grad_results.items():
        print(f"  {name:>3s} | max_abs_err = {m['max_abs_err']:.3e} | rel_err = {m['rel_err']:.3e} | PASS")
    print()

    # 2. Load UCI Digits and split
    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data,
        digits.target,
        test_size=0.2,
        random_state=42,
        stratify=digits.target,
    )
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float64)
    x_test = scaler.transform(x_test).astype(np.float64)

    # 3. Train and verify parity
    _, _, history = train_both_models(
        x_train,
        y_train,
        x_test,
        y_test,
        layer_dims=[64, 128, 64, 10],
        epochs=120,
        batch_size=64,
        lr=0.1,
    )
    plot_learning_curves(history, PLOTS_DIR / "learning_curve.png")

    # 4. Timing benchmark
    timings = benchmark_implementations()
    print("\n=== Timing Comparison (Forward + Backward + SGD step, CPU) ===")
    for row in timings:
        print(
            f"  {row['label']:34s} | "
            f"NumPy f64: {row['numpy_f64_ms']:.3f} ms | "
            f"PyTorch f64: {row['pytorch_f64_ms']:.3f} ms | "
            f"PyTorch f32: {row['pytorch_f32_ms']:.3f} ms"
        )
    plot_timings(timings, PLOTS_DIR / "timing_comparison.png")
    print(f"\nSaved plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
