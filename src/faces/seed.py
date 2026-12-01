"""Global reproducibility: seed Python, NumPy and PyTorch (CPU / CUDA / MPS)."""

import os
import random


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed every relevant RNG and configure cuDNN.

    Parameters
    ----------
    seed:
        Random seed for Python, NumPy and PyTorch (CPU and CUDA).
    deterministic:
        When True, forces cuDNN deterministic mode and disables the benchmark
        heuristic (slower but reproducible). When False (default), enables
        cudnn.benchmark for maximum speed on fixed-size inputs (e.g. 112x112).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic

        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            # MPS has no public seeding API; seeding CPU affects shared RNG.
            torch.manual_seed(seed)
    except ImportError:
        pass
