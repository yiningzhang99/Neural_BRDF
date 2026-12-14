"""KRRModel: kernel ridge regression with an RBF kernel, RGB channels share one Gram matrix.

    alpha = (K + lambda I)^{-1} (Y - mean_Y)          Y: (n, 3) log targets
    f(x*) = k(x*, X) alpha + mean_Y

Solved by Cholesky (torch.linalg.cholesky + cholesky_solve; same maths as
scipy.linalg.cho_factor / cho_solve, but runs on GPU too). Prediction is batched.

Stored model = training features (n x 4) + coefficients (n x 3) + mean (3) + lengthscale, lambda.
"""
from __future__ import annotations

import numpy as np
import torch

from ...common.base import BRDFModel, BYTES_F32
from ...common.config import get_device
from ...common.dataset import BRDFData
from ...common.features import N_FEATURES
from .rbf import rbf, rbf_gram_plus_diag

DTYPES = {"float64": torch.float64, "float32": torch.float32}


class KRRModel(BRDFModel):
    name = "krr"

    def __init__(self, lengthscale: float = 0.2, lam: float = 1e-3, device: str = "auto",
                 dtype: str = "float64", pred_batch: int = 8192, jitter: float = 0.0, **kw):
        super().__init__(lengthscale=lengthscale, lam=lam, dtype=dtype, **kw)
        self.device = get_device(device)
        self.dtype = DTYPES[dtype]
        self.pred_batch = pred_batch
        self.jitter = jitter
        self.X = self.alpha = self.L = None
        self.y_mean = None

    def _t(self, a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=self.dtype, device=self.device)

    def _factor(self, train: BRDFData):
        self.X = self._t(train.features)
        y = train.y
        self.y_mean = y.mean(0)
        Y = self._t(y - self.y_mean)
        ls, lam = self.hparams["lengthscale"], self.hparams["lam"]
        K = rbf_gram_plus_diag(self.X, ls, lam + self.jitter)
        # in-place factorization: K's memory is reused for L, so peak memory is ONE n x n matrix
        # (100k points in float64 = 80 GB fits a single H200; a separate output would need 160 GB)
        info = torch.empty((), dtype=torch.int32, device=self.device)
        torch.linalg.cholesky_ex(K, out=(K, info))
        if int(info) != 0:
            raise np.linalg.LinAlgError(f"Cholesky failed (lengthscale={ls}, lam={lam}); increase lam")
        L = K
        self.L = L
        self.alpha = torch.cholesky_solve(Y, L)          # (n, 3)
        return Y

    def fit(self, train: BRDFData, val: BRDFData | None = None) -> dict:
        self._factor(train)
        self.L = None                 # KRR only needs alpha; free the n x n factor
        return {}

    @torch.no_grad()
    def predict(self, data: BRDFData) -> np.ndarray:
        Xs = self._t(data.features)
        ls = self.hparams["lengthscale"]
        out = [rbf(Xs[i:i + self.pred_batch], self.X, ls) @ self.alpha
               for i in range(0, len(Xs), self.pred_batch)]
        return torch.cat(out).double().cpu().numpy() + self.y_mean

    def storage_bytes(self) -> int:
        n = len(self.X)
        return (n * N_FEATURES + n * 3 + 3 + 2) * BYTES_F32
