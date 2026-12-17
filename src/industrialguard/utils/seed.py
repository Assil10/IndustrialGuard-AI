"""Reproducibility helpers."""

from __future__ import annotations

import random


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch RNGs when available."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Deterministic kernels improve reproducibility at a small speed cost.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover - torch is optional at import time
        pass


def seed_worker(worker_id: int) -> None:
    """Seed a DataLoader worker deterministically."""
    import numpy as np

    worker_seed = 42 + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
