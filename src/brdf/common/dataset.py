"""BRDFData: the one container every model receives.

It carries BOTH representations of the same points, so each model takes what it needs:
    angles   (N,3) [theta_h, theta_d, phi_d]  radians  -> GGX converts to wi / wo
    features (N,4) unified encoding           float32  -> MLP / KRR / GP
    f        (N,3) linear RGB BRDF value
    y        (N,3) log(eps + f), the training target for every model
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from . import features as F
from . import merl_io
from .splits import load_split, split_path, train_indices


@dataclass
class BRDFData:
    idx: np.ndarray
    angles: np.ndarray
    f: np.ndarray
    eps: float
    features: np.ndarray = field(init=False)
    y: np.ndarray = field(init=False)

    def __post_init__(self):
        self.features = F.encode(self.angles)
        self.y = F.to_log(self.f, self.eps)

    def __len__(self):
        return len(self.idx)

    @cached_property
    def directions(self) -> tuple[np.ndarray, np.ndarray]:
        """(wi, wo), each (N,3) unit vectors in the local shading frame (z = normal)."""
        return merl_io.half_diff_to_in_out(self.angles)


class Material:
    """One MERL material loaded once; slice it into BRDFData by flat indices."""

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.eps = float(cfg["eps"])
        path = Path(cfg["paths"]["merl_dir"]) / f"{name}.binary"
        self.table = merl_io.read_merl(path)                   # (N_TOTAL, 3) float64
        self.angles = merl_io.grid_angles()                    # (N_TOTAL, 3)
        self.valid = merl_io.valid_mask(self.table, self.angles, cfg.get("min_cos", 0.0))
        self._split = None
        self._splits_dir = cfg["paths"]["splits_dir"]

    @property
    def valid_idx(self) -> np.ndarray:
        return np.flatnonzero(self.valid)

    def take(self, idx: np.ndarray) -> BRDFData:
        idx = np.asarray(idx)
        return BRDFData(idx=idx, angles=self.angles[idx], f=self.table[idx], eps=self.eps)

    @property
    def split(self) -> dict:
        if self._split is None:
            p = split_path(self._splits_dir, self.name)
            if not p.exists():
                raise FileNotFoundError(f"{p} missing: run experiments/02_make_splits.py")
            self._split = load_split(p)
        return self._split

    def train(self, n, seed: int) -> BRDFData:
        return self.take(train_indices(self.split, n, seed))

    def val(self) -> BRDFData:
        return self.take(self.split["val"])

    def test(self) -> BRDFData:
        return self.take(self.split["test"])
