"""GGXModel: fit the 8 GGX parameters by nonlinear least squares in log space.

Objective (same target as every learned model):
    min_theta  sum_{points, rgb} ( log(eps + f_GGX(theta)) - log(eps + f_true) )^2

Solved with scipy.optimize.least_squares (trust-region reflective) from several initial
guesses (a deterministic grid over roughness / specular strength + random restarts);
the best training loss wins.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..common.base import BRDFModel, BYTES_F32
from ..common.dataset import BRDFData
from .ggx import N_PARAMS, PARAM_NAMES, cosines, ggx_eval, to_physical, to_unconstrained


class GGXModel(BRDFModel):
    name = "ggx"

    def __init__(self, n_random_inits: int = 8, alphas=(0.05, 0.2, 0.5), ks_scales=(0.1, 1.0),
                 max_nfev: int = 2000, seed: int = 0, **kw):
        super().__init__(n_random_inits=n_random_inits, alphas=list(alphas),
                         ks_scales=list(ks_scales), max_nfev=max_nfev, seed=seed, **kw)
        self.params = None

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _geom(data: BRDFData):
        wi, wo = data.directions
        return cosines(wi, wo)

    def _initial_guesses(self, y: np.ndarray, eps: float) -> list[np.ndarray]:
        f = np.clip(np.exp(y) - eps, 0, None)
        kd0 = np.maximum(np.median(f, axis=0) * np.pi, 1e-4)        # diffuse level from median
        guesses = []
        for a in self.hparams["alphas"]:
            for s in self.hparams["ks_scales"]:
                guesses.append(np.r_[kd0, np.full(3, s), a, 0.05])
        rng = np.random.default_rng(self.hparams["seed"])
        for _ in range(self.hparams["n_random_inits"]):
            guesses.append(np.r_[kd0 * np.exp(rng.normal(0, 1, 3)),
                                 np.exp(rng.uniform(np.log(1e-3), np.log(10), 3)),
                                 np.exp(rng.uniform(np.log(0.01), np.log(0.8))),
                                 rng.uniform(0.01, 0.9)])
        return [to_unconstrained(g) for g in guesses]

    # ---------------------------------------------------------------- interface
    def fit(self, train: BRDFData, val: BRDFData | None = None) -> dict:
        geom = self._geom(train)
        y, eps = train.y, train.eps

        def resid(theta):
            fp = ggx_eval(to_physical(theta), *geom)
            return (np.log(eps + fp) - y).ravel()

        best, best_cost, n_eval = None, np.inf, 0
        for t0 in self._initial_guesses(y, eps):
            r = least_squares(resid, t0, method="trf", x_scale="jac",
                              max_nfev=self.hparams["max_nfev"])
            n_eval += r.nfev
            if r.cost < best_cost:
                best, best_cost = r.x, r.cost
        self.params = to_physical(best)
        return {"n_inits": len(self._initial_guesses(y, eps)), "nfev": n_eval,
                "train_log_rmse": float(np.sqrt(2 * best_cost / y.size))}

    def predict(self, data: BRDFData) -> np.ndarray:
        return np.log(data.eps + ggx_eval(self.params, *self._geom(data)))

    def storage_bytes(self) -> int:
        return N_PARAMS * BYTES_F32

    def describe(self) -> dict:
        d = {k: v for k, v in self.hparams.items() if k in ("n_random_inits", "max_nfev")}
        if self.params is not None:
            d.update({k: float(v) for k, v in zip(PARAM_NAMES, self.params)})
        return d
