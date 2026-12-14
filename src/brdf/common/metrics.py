"""Evaluation metrics (tasks.md §3.4). One implementation for every model."""
from __future__ import annotations

import time
import tracemalloc
from contextlib import contextmanager

import numpy as np
from scipy.stats import spearmanr

from .features import from_log

BYTES_F32 = 4
MERL_N = 90 * 90 * 180


# ---------------------------------------------------------------- accuracy
def log_rmse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """RMSE in log(eps+f) space, pooled over points and RGB channels."""
    return float(np.sqrt(np.mean((np.asarray(y_pred, np.float64) - y_true) ** 2)))


def linear_rmse(y_pred: np.ndarray, f_true: np.ndarray, eps: float) -> float:
    """RMSE after mapping predictions back to linear BRDF units."""
    f_pred = from_log(np.asarray(y_pred, np.float64), eps)
    return float(np.sqrt(np.mean((f_pred - f_true) ** 2)))


def accuracy(y_pred: np.ndarray, data) -> dict:
    return {
        "log_rmse": log_rmse(y_pred, data.y),
        "linear_rmse": linear_rmse(y_pred, data.f, data.eps),
    }


# ---------------------------------------------------------------- storage
def merl_table_bytes() -> int:
    """Raw MERL table at float32: 90*90*180 cells x 3 channels."""
    return MERL_N * 3 * BYTES_F32


# ---------------------------------------------------------------- GP uncertainty
def gp_uncertainty(y_pred: np.ndarray, std: np.ndarray, y_true: np.ndarray, k: float = 2.0) -> dict:
    """How well posterior std predicts the actual error (log space, pooled over channels).

    spearman : rank correlation between std and |error| (higher = std is a good error flag)
    coverage : fraction of truths inside mean ± k*std (k=2 -> ~95.4% if calibrated Gaussian)
    """
    err = np.abs(np.asarray(y_pred) - y_true).ravel()
    s = np.asarray(std).ravel()
    rho = spearmanr(s, err).correlation
    return {
        "spearman_std_abserr": float(rho),
        f"coverage_{int(k)}sigma": float(np.mean(err <= k * s)),
        "mean_std": float(np.mean(s)),
    }


# ---------------------------------------------------------------- cost
class Cost:
    def __init__(self):
        self.train_time_s = 0.0
        self.peak_mem_mb = 0.0


@contextmanager
def measure(device: str = "cpu"):
    """Wall time + peak memory of the block. GPU: torch peak allocated; CPU: tracemalloc peak
    (numpy allocations are tracked)."""
    cost = Cost()
    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    else:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        yield cost
    finally:
        if use_cuda:
            import torch

            torch.cuda.synchronize()
            cost.peak_mem_mb = torch.cuda.max_memory_allocated() / 2**20
        else:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            cost.peak_mem_mb = peak / 2**20
        cost.train_time_s = time.perf_counter() - t0
