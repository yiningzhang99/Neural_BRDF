"""Train / val / test splits (tasks.md §3.3).

Per material we store, as indices into the flat MERL table (length 1,458,000):
    test   : n_test valid points        (fixed, shared by every experiment)
    val    : n_val valid points         (fixed, used for hyper-parameter selection)
    pool   : all remaining valid points
    perm_s : a permutation of pool for each training seed s

Training set for (n, seed) = pool[perm_s[:n]]  ->  subsets are NESTED in n
(128 ⊂ 256 ⊂ ... ⊂ all) for a given seed, which makes learning curves less noisy.
Sampling is uniform over valid grid cells (decision (a) in the design discussion).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def split_path(splits_dir: str | Path, material: str) -> Path:
    return Path(splits_dir) / f"{material}.npz"


def make_split(valid_idx: np.ndarray, n_test: int, n_val: int, split_seed: int,
               train_seeds: list[int]) -> dict:
    rng = np.random.default_rng(split_seed)
    shuffled = rng.permutation(valid_idx)
    test = np.sort(shuffled[:n_test])
    val = np.sort(shuffled[n_test:n_test + n_val])
    pool = np.sort(shuffled[n_test + n_val:])
    out = {"test": test, "val": val, "pool": pool}
    for s in train_seeds:
        out[f"perm_{s}"] = np.random.default_rng(1000 + s).permutation(len(pool)).astype(np.int32)
    return {k: v.astype(np.int32) for k, v in out.items()}


def save_split(split: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **split)


def load_split(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def train_indices(split: dict, n: int | str, seed: int) -> np.ndarray:
    """Flat-table indices of the training set of size n ('all' = whole pool)."""
    pool = split["pool"]
    if n == "all":
        return pool
    n = int(n)
    if n > len(pool):
        raise ValueError(f"n={n} > pool size {len(pool)}")
    key = f"perm_{seed}"
    if key not in split:
        raise KeyError(f"split has no permutation for seed {seed}")
    return pool[split[key][:n]]
