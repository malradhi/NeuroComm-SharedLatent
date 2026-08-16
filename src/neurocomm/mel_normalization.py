from pathlib import Path
import numpy as np
import torch


def load_mel_stats(path):
    """Load per-Mel-bin training statistics saved by fit_mel_normalization.py."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Mel normalization statistics not found: {p}. "
            "Run scripts/fit_mel_normalization.py on the training manifest first."
        )
    z = np.load(p)
    return {
        "mean": np.asarray(z["mean"], dtype=np.float32).reshape(1, 1, -1),
        "std": np.asarray(z["std"], dtype=np.float32).reshape(1, 1, -1),
    }


def normalize_mel(x, stats, eps=1e-8):
    """Normalize [B,T,F] or [T,F] Mel tensors/arrays with training-only stats."""
    if stats is None:
        return x
    if torch.is_tensor(x):
        mean = torch.as_tensor(stats["mean"], device=x.device, dtype=x.dtype)
        std = torch.as_tensor(stats["std"], device=x.device, dtype=x.dtype)
        if x.ndim == 2:
            mean, std = mean[0], std[0]
        return (x - mean) / (std + eps)
    arr = np.asarray(x)
    mean = stats["mean"]
    std = stats["std"]
    if arr.ndim == 2:
        mean, std = mean[0], std[0]
    return (arr - mean) / (std + eps)


def denormalize_mel(x, stats):
    """Invert normalize_mel."""
    if stats is None:
        return x
    if torch.is_tensor(x):
        mean = torch.as_tensor(stats["mean"], device=x.device, dtype=x.dtype)
        std = torch.as_tensor(stats["std"], device=x.device, dtype=x.dtype)
        if x.ndim == 2:
            mean, std = mean[0], std[0]
        return x * std + mean
    arr = np.asarray(x)
    mean = stats["mean"]
    std = stats["std"]
    if arr.ndim == 2:
        mean, std = mean[0], std[0]
    return arr * std + mean
