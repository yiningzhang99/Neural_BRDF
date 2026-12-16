"""GGXModel: fit the 8 GGX parameters by nonlinear least squares in log space.

Objective (same target as every learned model):
    min_theta  sum_{points, rgb} ( log(eps + f_GGX(theta)) - log(eps + f_true) )^2

Solved with scipy.optimize.least_squares (trust-region reflective) from several initial
guesses (a deterministic grid over roughness / specular strength + random restarts);
the best training loss wins.

GGX2Model (n_lobes = 2, 13 parameters) adds two more starts built from the best one-lobe fit
plus a weak second lobe, so its training loss is never worse than the one-lobe model's.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..common.base import BRDFModel, BYTES_F32
from ..common.dataset import BRDFData
from .ggx import cosines, ggx_eval, n_params, param_names, to_physical, to_unconstrained


class GGXModel(BRDFModel):
    name = "ggx"

    def __init__(self, n_random_inits: int = 8, alphas=(0.05, 0.2, 0.5), ks_scales=(0.1, 1.0),
                 max_nfev: int = 2000, seed: int = 0, n_lobes: int = 1,
                 alpha_sets=((0.05, 0.3), (0.02, 0.15), (0.1, 0.6)), alpha_max: float | None = None,
                 **kw):
        extra = {} if n_lobes == 1 else {"n_lobes": n_lobes, "alpha_sets": [list(a) for a in alpha_sets]}
        if alpha_max is not None:
            extra["alpha_max"] = alpha_max
        self.alpha_max = alpha_max
        super().__init__(n_random_inits=n_random_inits, alphas=list(alphas),
                         ks_scales=list(ks_scales), max_nfev=max_nfev, seed=seed, **extra, **kw)
        self.n_lobes = n_lobes
        self.params = None

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _geom(data: BRDFData):
        wi, wo = data.directions
        return cosines(wi, wo)

    def _initial_guesses(self, y: np.ndarray, eps: float) -> list[np.ndarray]:
        f = np.clip(np.exp(y) - eps, 0, None)
        kd0 = np.maximum(np.median(f, axis=0) * np.pi, 1e-4)        # diffuse level from median
        sets = ([[a] for a in self.hparams["alphas"]] if self.n_lobes == 1
                else self.hparams["alpha_sets"])                     # one alpha per lobe
        guesses = []
        for alist in sets:
            for s in self.hparams["ks_scales"]:
                guesses.append(np.concatenate([kd0] + [np.r_[np.full(3, s), a, 0.05] for a in alist]))
        rng = np.random.default_rng(self.hparams["seed"])
        for _ in range(self.hparams["n_random_inits"]):
            g = [kd0 * np.exp(rng.normal(0, 1, 3))]
            for _ in range(self.n_lobes):
                g.append(np.r_[np.exp(rng.uniform(np.log(1e-3), np.log(10), 3)),
                               np.exp(rng.uniform(np.log(0.01), np.log(0.8))),
                               rng.uniform(0.01, 0.9)])
            guesses.append(np.concatenate(g))
        return [to_unconstrained(g, self.alpha_max) for g in guesses]

    # ---------------------------------------------------------------- interface
    def fit(self, train: BRDFData, val: BRDFData | None = None) -> dict:
        geom = self._geom(train)
        y, eps = train.y, train.eps

        def resid(theta):
            fp = ggx_eval(to_physical(theta, self.alpha_max), *geom)
            return (np.log(eps + fp) - y).ravel()

        starts = self._initial_guesses(y, eps)
        n_eval = 0
        if self.n_lobes == 2:
            # warm starts: best one-lobe fit + a weak second lobe (sharper or broader)
            hp1 = {k: self.hparams[k] for k in ("n_random_inits", "alphas", "ks_scales", "max_nfev", "seed")}
            one = GGXModel(**hp1)
            n_eval += one.fit(train)["nfev"]
            p1 = one.params
            for a2 in (0.03, 0.3):
                starts.append(to_unconstrained(np.r_[p1, 0.01 * p1[3:6], a2, p1[7]], self.alpha_max))
        best, best_cost = None, np.inf
        for t0 in starts:
            r = least_squares(resid, t0, method="trf", x_scale="jac",
                              max_nfev=self.hparams["max_nfev"])
            n_eval += r.nfev
            if r.cost < best_cost:
                best, best_cost = r.x, r.cost
        self.params = to_physical(best, self.alpha_max)
        return {"n_inits": len(starts), "nfev": n_eval,
                "train_log_rmse": float(np.sqrt(2 * best_cost / y.size))}

    def predict(self, data: BRDFData) -> np.ndarray:
        return np.log(data.eps + ggx_eval(self.params, *self._geom(data)))

    def storage_bytes(self) -> int:
        return n_params(self.n_lobes) * BYTES_F32

    def describe(self) -> dict:
        d = {k: v for k, v in self.hparams.items() if k in ("n_random_inits", "max_nfev", "n_lobes")}
        if self.params is not None:
            d.update({k: float(v) for k, v in zip(param_names(self.n_lobes), self.params)})
        return d


class GGX2Model(GGXModel):
    """Lambert + two GGX lobes (13 parameters): the stronger analytic baseline.
    Roughness is kept in (0, 1] (alpha_max = 1); every one-lobe fit already lies in [0.05, 0.84]."""
    name = "ggx2"

    def __init__(self, n_lobes: int = 2, alpha_max: float = 1.0, **kw):
        if n_lobes != 2:
            raise ValueError("GGX2Model has exactly two lobes")
        super().__init__(n_lobes=2, alpha_max=alpha_max, **kw)
