"""GPModel: Gaussian-process regression with the SAME kernel and training points as KRR.

Model (per RGB channel c, shared kernel):  y_c ~ GP(mean_c, s_c^2 k) + N(0, sn_c^2),
with the noise ratio sn_c^2 / s_c^2 fixed to KRR's lambda. Then
  * posterior mean  = k*^T (K + lambda I)^{-1} (y - mean)   == KRR prediction exactly;
  * amplitude s_c^2 has a closed-form MLE given lambda:  s_c^2 = y_c^T (K + lambda I)^{-1} y_c / n;
  * latent variance      var_f = s_c^2 (1 - k*^T (K + lambda I)^{-1} k*)
    predictive variance  var_y = var_f + lambda s_c^2.

log_marginal_likelihood() (amplitude profiled out) lets us pick (lengthscale, lambda) by
evidence instead of validation error, for comparison (T9): either the best point of the KRR
grid, or a continuous optimum (fit_by_evidence, L-BFGS-B started from that grid point).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ...common.base import BYTES_F32
from ...common.dataset import BRDFData
from .krr import KRRModel
from .rbf import rbf


class GPModel(KRRModel):
    name = "gp"

    def fit(self, train: BRDFData, val: BRDFData | None = None) -> dict:
        Y = self._factor(train)
        n = len(Y)
        self.sf2 = ((Y * self.alpha).sum(0) / n).double().cpu().numpy()   # (3,) amplitude MLE
        self._logdet = 2.0 * torch.log(torch.diagonal(self.L)).sum().item()
        return {"sf2": self.sf2.tolist(), "lml": self.log_marginal_likelihood()}

    def log_marginal_likelihood(self) -> float:
        """Sum over RGB of log p(y_c | X, lengthscale, lambda, s_c^2 = MLE)."""
        n = len(self.X)
        per_c = -0.5 * n * np.log(self.sf2) - 0.5 * self._logdet - 0.5 * n - 0.5 * n * math.log(2 * math.pi)
        return float(per_c.sum())

    @torch.no_grad()
    def predict_with_std(self, data: BRDFData, predictive: bool = True):
        """Returns mean (N,3) and std (N,3) in log space."""
        Xs = self._t(data.features)
        ls, lam = self.hparams["lengthscale"], self.hparams["lam"]
        means, qs = [], []
        for i in range(0, len(Xs), self.pred_batch):
            Ks = rbf(Xs[i:i + self.pred_batch], self.X, ls)                 # (b, n)
            means.append(Ks @ self.alpha)
            V = torch.linalg.solve_triangular(self.L, Ks.T, upper=False)    # (n, b)
            qs.append((V * V).sum(0))                                       # k*^T (K+lam I)^-1 k*
        mean = torch.cat(means).double().cpu().numpy() + self.y_mean
        q = torch.cat(qs).double().cpu().numpy()
        var = np.clip(1.0 - q, 0.0, None)[:, None] * self.sf2[None, :]
        if predictive:
            var = var + lam * self.sf2[None, :]
        return mean, np.sqrt(var)

    @classmethod
    def fit_by_evidence(cls, train: BRDFData, lengthscale0: float, lam0: float,
                        ls_bounds=(1e-3, 20.0), lam_bounds=(1e-9, 1.0), **kw):
        """Continuous type-II maximum likelihood: maximize the (amplitude-profiled) log marginal
        likelihood over (log lengthscale, log lambda) with L-BFGS-B, starting from a grid point.
        Gradients by finite differences (2 parameters, each evaluation = one n x n Cholesky).
        Returns (fitted model, scipy result)."""
        from scipy.optimize import minimize

        def nlml(theta):
            ls, lam = np.exp(theta)
            m = cls(lengthscale=float(ls), lam=float(lam), **kw)
            try:
                m.fit(train)
            except np.linalg.LinAlgError:
                return 1e12
            return -m.log_marginal_likelihood()

        bounds = [tuple(np.log(ls_bounds)), tuple(np.log(lam_bounds))]
        res = minimize(nlml, np.log([lengthscale0, lam0]), method="L-BFGS-B", bounds=bounds,
                       options={"eps": 1e-4, "maxiter": 100})
        ls, lam = np.exp(res.x)
        model = cls(lengthscale=float(ls), lam=float(lam), **kw)
        model.fit(train)
        return model, res

    def storage_bytes_with_variance(self) -> int:
        """Mean-only storage + the Cholesky factor (lower triangle) needed for variances."""
        n = len(self.X)
        return self.storage_bytes() + (n * (n + 1) // 2 + 3) * BYTES_F32
