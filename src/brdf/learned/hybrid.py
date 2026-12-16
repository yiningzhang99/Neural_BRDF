"""Physics prior + learned residual: GGX fitted first, then an MLP or KRR fitted to what GGX misses.

    y_hat(x) = y_GGX(x) + r_hat(x),      r_hat trained on  r = y - y_GGX   (log space)

Fair-comparison contract (same as every other model):
  * the GGX part is EXACTLY the GGX baseline for this (n, seed): same training points, same
    hyper-parameters, same seed, so its parameters equal the ggx row of the results table;
  * the residual learner gets the same grid, budget and early-stopping rule as the plain learner;
    its validation targets are y_val - y_GGX(x_val), with GGX fitted on the training set only;
  * storage = GGX (32 B) + the learner.
With KRR as the learner this is a GP / KRR whose prior mean is the fitted GGX instead of a constant.

The GGX fit does not depend on the learner's grid point, so it is cached per (training set, seed):
a 48-point KRR grid fits GGX once, not 48 times.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np

from ..analytic.fit import GGXModel
from ..common.base import BRDFModel
from ..common.dataset import BRDFData
from .kernel.krr import KRRModel
from .neural.mlp import MLPModel

GGX_DEFAULTS = {"n_random_inits": 8, "alphas": [0.05, 0.2, 0.5], "ks_scales": [0.1, 1.0], "max_nfev": 2000}
_GGX_CACHE: dict[str, np.ndarray] = {}


def _with_y(data: BRDFData, y: np.ndarray) -> BRDFData:
    d = copy.copy(data)          # shares angles / features; only the target changes
    d.y = y
    return d


class _ResidualModel(BRDFModel):
    learner_cls: type = None

    def __init__(self, ggx: dict | None = None, seed: int = 0, device: str = "auto", **learner_hp):
        ggx_hp = {**GGX_DEFAULTS, **(ggx or {})}
        super().__init__(ggx=ggx_hp, seed=seed, **{k: v for k, v in learner_hp.items() if k != "ckpt_path"})
        self.base = GGXModel(seed=seed, **ggx_hp)
        self.learner = self.learner_cls(seed=seed, device=device, **learner_hp)

    def _fit_base(self, train: BRDFData) -> None:
        h = hashlib.md5()
        h.update(np.ascontiguousarray(train.idx).tobytes())
        h.update(np.ascontiguousarray(train.y).tobytes())
        h.update(json.dumps(self.base.hparams, sort_keys=True).encode())
        key = h.hexdigest()
        if key not in _GGX_CACHE:
            self.base.fit(train)
            _GGX_CACHE[key] = self.base.params
        self.base.params = _GGX_CACHE[key]

    def fit(self, train: BRDFData, val: BRDFData | None = None) -> dict:
        self._fit_base(train)
        res_train = _with_y(train, train.y - self.base.predict(train))
        res_val = None if val is None else _with_y(val, val.y - self.base.predict(val))
        info = self.learner.fit(res_train, res_val) or {}
        return {**info, "ggx_train_log_rmse": float(np.sqrt(np.mean(res_train.y ** 2)))}

    def predict(self, data: BRDFData) -> np.ndarray:
        return self.base.predict(data) + self.learner.predict(data)

    def storage_bytes(self) -> int:
        return self.base.storage_bytes() + self.learner.storage_bytes()

    def describe(self) -> dict:
        d = {k: v for k, v in self.learner.describe().items()}
        d["ggx"] = self.base.describe()
        return d


class GGXMLPModel(_ResidualModel):
    name = "ggx_mlp"
    learner_cls = MLPModel


class GGXKRRModel(_ResidualModel):
    name = "ggx_krr"
    learner_cls = KRRModel
