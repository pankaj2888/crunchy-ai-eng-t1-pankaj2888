# Neural Network from Scratch (NumPy) vs PyTorch

Implementation of a 3-layer MLP (`64 -> 128 -> 64 -> 10`, two hidden `tanh` layers + Softmax Cross-Entropy loss) built from first principles in pure NumPy (no autograd), verified with central finite differences, trained on the UCI Handwritten Digits dataset, and cross-checked against an identically initialized PyTorch network.

## Repository Contents

- [`numpy_net.py`](numpy_net.py) — Pure NumPy MLP (`NumPyMLP`), `tanh` / `tanh_backward`, numerically stable `softmax_cross_entropy`, manual backpropagation, and SGD step.
- [`pytorch_net.py`](pytorch_net.py) — Identical `PyTorchMLP` (`nn.Linear` + `nn.Tanh`) with exact weight/bias copying from `NumPyMLP`.
- [`grad_check.py`](grad_check.py) — Central finite-difference gradient verification ($\epsilon = 10^{-6}$, `float64`).
- [`train_and_compare.py`](train_and_compare.py) — End-to-end training on `sklearn.datasets.load_digits`, initial & post-training parity checks, learning curve & timing plots.
- [`test_networks.py`](test_networks.py) — Unit tests for gradient verification and NumPy/PyTorch equivalence.
- [`env_check.py`](env_check.py) — Environment and device verification script.
- [`colab_gpu_check.ipynb`](colab_gpu_check.ipynb) — Google Colab T4 GPU verification notebook (`nvidia-smi` + CUDA matmul check).
- [`MATH.md`](MATH.md) — First-principles derivation of the backward pass for a single dense layer and Softmax Cross-Entropy.
- [`requirements.txt`](requirements.txt) — Pinned `venv` dependencies.

---

## 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python env_check.py
```

Observed local environment:
- Python `3.14.8`, `numpy==2.5.5`, `torch==2.15.0+cpu`, `matplotlib==3.11.2`, `scikit-learn==1.9.1`
- Local machine has no active CUDA GPU (`torch.cuda.is_available() == False`); [`colab_gpu_check.ipynb`](colab_gpu_check.ipynb) is provided for Google Colab T4 GPU confirmation.

---

## 2. Finite-Difference Gradient Check

Run `python grad_check.py` (central differences, $\epsilon = 10^{-6}$, `float64`):

| Parameter | Max Abs Error | Relative L2 Error | Status |
|---|---:|---:|:---:|
| `W1` | `1.792e-10` | `7.003e-10` | PASS |
| `b1` | `1.253e-10` | `1.171e-09` | PASS |
| `W2` | `1.971e-10` | `8.997e-10` | PASS |
| `b2` | `1.182e-10` | `8.224e-10` | PASS |
| `W3` | `1.863e-10` | `5.163e-10` | PASS |
| `b3` | `1.254e-10` | `4.165e-10` | PASS |

---

## 3. Training & NumPy vs PyTorch Equivalence

Run `python train_and_compare.py`:
- **Dataset**: UCI Handwritten Digits (`sklearn.datasets.load_digits`, 1,797 samples, 64 features, 10 classes), stratified 80/20 split, `StandardScaler` fit on train split.
- **Hyperparameters**: `[64, 128, 64, 10]`, `float64`, `batch_size=64`, `lr=0.1`, `epochs=120`, identical mini-batch permutations.

### Parity Checkpoints
- **Before training**:
  - `logits_max_abs_diff`: `8.882e-16`
  - `loss_abs_diff`: `4.441e-16`
  - `weight_grad_max_abs_diff`: `4.163e-17`
  - `bias_grad_max_abs_diff`: `4.163e-17`
- **After 120 epochs**:
  - NumPy final train / test accuracy: `1.0000 / 0.9750`
  - PyTorch final train / test accuracy: `1.0000 / 0.9750`
  - Final test logits max abs diff: `1.066e-14`
  - Final weights max abs diff: `8.882e-16`

![Learning Curve](plots/learning_curve.png)

---

## 4. Timing Comparison & Gap Explanation

Mean wall-clock latency per forward + backward + SGD step (CPU, warmed up):

| Workload | NumPy (`float64`) | PyTorch CPU (`float64`) | PyTorch CPU (`float32`) |
|---|---:|---:|---:|
| Small (`B=64`, `64-128-64-10`) | `0.279 ms` | `0.485 ms` | `0.331 ms` |
| Medium (`B=256`, `128-256-128-10`) | `2.853 ms` | `1.449 ms` | `0.876 ms` |
| Large (`B=1024`, `512-1024-512-64`) | `94.828 ms` | `83.213 ms` | `24.940 ms` |

![Timing Comparison](plots/timing_comparison.png)

### Why the performance gap behaves this way
1. **Small matrices (`B=64`) — NumPy wins (`0.279 ms` vs `0.485 ms`)**: When GEMMs are tiny, compute takes microseconds and fixed framework overhead dominates. PyTorch pays per-op C++ dispatcher overhead, dynamic autograd `Node` graph allocation during forward, and `zero_grad`/`optimizer.step()` Python wrapper overhead, whereas NumPy calls BLAS directly with minimal bookkeeping.
2. **Medium & large matrices (`B=256`, `B=1024`) — PyTorch pulls ahead**: As tensor sizes grow, BLAS/oneDNN compute and memory bandwidth dominate dispatcher overhead. PyTorch executes fused C++ tensor kernels, better parallelizes element-wise ops (`tanh`, backward Hadamard products, in-place SGD updates) via OpenMP threads, and avoids repeated intermediate array allocations (`1 - a * a`, `exp(shifted)`, copies) that the Python NumPy loop allocates every step.
3. **Precision effect (`float32` vs `float64`)**: PyTorch in `float32` (`24.940 ms` on Large) is ~3.8× faster than NumPy `float64` (`94.828 ms`) because 32-bit floats halve memory traffic, double SIMD vector lane throughput (AVX2/AVX-512), and fit larger tiles inside L1/L2 CPU caches. On a CUDA GPU (via [`colab_gpu_check.ipynb`](colab_gpu_check.ipynb)), large batched GEMMs widen this gap by another order of magnitude.
