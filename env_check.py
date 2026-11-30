"""Environment and device verification script."""

from __future__ import annotations

import platform
import sys

import matplotlib
import numpy as np
import sklearn
import torch


def main() -> None:
    print("=== Environment & Device Check ===")
    print(f"Python:       {sys.version.split()[0]} ({sys.executable})")
    print(f"Platform:     {platform.platform()}")
    print(f"NumPy:        {np.__version__}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"Matplotlib:   {matplotlib.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"CUDA avail:   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device:  {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA device:  None locally (CPU mode; see colab_gpu_check.ipynb for Colab T4 GPU)")


if __name__ == "__main__":
    main()
