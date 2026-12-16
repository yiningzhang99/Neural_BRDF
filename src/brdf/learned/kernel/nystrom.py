"""NystromKRRModel: kernel ridge regression restricted to m centres (Nystrom / subset of regressors).

Exact KRR stores every training point, so its storage grows with n and its O(n^3) solve stops at
~100k points. Nystrom keeps m << n centres C (a uniform random subset of the training points) and
fits the coefficients on ALL n points:

    f(x) = k(x, C) beta + mean_Y,
    beta = argmin ||Y - K_nm beta||^2 + lambda beta^T K_mm beta        (same RBF kernel and lambda as KRR)

With m = n and C = X this is exactly KRR's (K + lambda I)^{-1} Y. Storage is m x (4 + 3) floats,
so m can be matched to an MLP's byte count.

Numerics (float64). Whitened features: K_mm = U S U^T, keep the r eigenvalues above
rel_tol * max (the rest are rounding noise), T = U_r S_r^{-1/2}, Phi = K_nm T (n x r). Then
    H = Phi^T Phi,  c = Phi^T Y   (accumulated over row blocks, O(n m r)),
    gamma = (H + lambda I)^{-1} c,   beta = T gamma.
H is a sum of Gram blocks, so it is positive semi-definite by construction. (Forming G = K_nm^T K_nm
first and whitening afterwards amplifies G's rounding error by cond(K_mm), which made H indefinite
for long lengthscales.) The O(n m r) pass is shared by every lambda, so the lambda grid costs only
r x r solves.

Hyper-parameters (picked on validation log-RMSE, like every model):
    lengthscale : chosen with G built on a random `select_n` subset of the training set
                  (one O(n m^2) pass per lengthscale on 1M points would take hours in float64);
    lambda      : chosen on the full training set at that lengthscale (one more pass).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ...common.base import BRDFModel, BYTES_F32
from ...common.config import get_device
from ...common.dataset import BRDFData
from ...common.features import N_FEATURES
from ...common.metrics import log_rmse
from .rbf import rbf

DTYPES = {"float64": torch.float64, "float32": torch.float32}
LENGTHSCALES = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
LAMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


class NystromKRRModel(BRDFModel):
    name = "nystrom"

    def __init__(self, n_centers: int = 1024, lengthscales=LENGTHSCALES, lams=LAMS,
                 select_n: int = 100_000, seed: int = 0, device: str = "auto", dtype: str = "float64",
                 block_entries: int = 2**25, pred_batch: int = 8192, ckpt_path: str | None = None,
                 rel_tol: float = 1e-10, **kw):
        super().__init__(n_centers=n_centers, lengthscales=list(lengthscales), lams=list(lams),
                         select_n=select_n, seed=seed, dtype=dtype, **kw)
        self.device = get_device(device)
        self.dtype = DTYPES[dtype]
        self.block_entries = block_entries
        self.pred_batch = pred_batch
        self.ckpt_path = ckpt_path
        self.rel_tol = rel_tol
        self.C = self.beta = self.y_mean = None
        self.lengthscale = self.lam = self.rank = None

    def _t(self, a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=self.dtype, device=self.device)

    # ---------------------------------------------------------------- linear algebra
    def _whitener(self, ls: float) -> torch.Tensor:
        """T = U_r S_r^{-1/2} from K_mm = U S U^T (eigenvalues below rel_tol * max dropped)."""
        s, U = torch.linalg.eigh(rbf(self.C, self.C, ls))
        keep = s > self.rel_tol * s.max()
        return U[:, keep] / s[keep].sqrt()

    def _accumulate(self, X: torch.Tensor, Y: torch.Tensor, ls: float, T: torch.Tensor):
        """H = Phi^T Phi and c = Phi^T Y with Phi = K_nm T, over row blocks of ~block_entries entries."""
        m, r = T.shape
        H = torch.zeros((r, r), dtype=self.dtype, device=self.device)
        c = torch.zeros((r, Y.shape[1]), dtype=self.dtype, device=self.device)
        step = max(256, self.block_entries // m)
        for i in range(0, len(X), step):
            P = rbf(X[i:i + step], self.C, ls) @ T
            H.addmm_(P.T, P)
            c.addmm_(P.T, Y[i:i + step])
            del P
        return H, c

    @staticmethod
    def _lambda_path(H, c, T, lams):
        """beta (m, 3) for every lambda (None where the factorization fails)."""
        eye = torch.eye(len(H), dtype=H.dtype, device=H.device)
        betas = []
        for lam in lams:
            R, info = torch.linalg.cholesky_ex(H + lam * eye)
            betas.append(T @ torch.cholesky_solve(c, R) if int(info) == 0 else None)
        return betas

    def _predict_many(self, Xs: torch.Tensor, betas, ls: float) -> list[np.ndarray]:
        ok = [bt for bt in betas if bt is not None]
        if not ok:
            return [None] * len(betas)
        B = torch.cat(ok, dim=1)                                             # (m, 3 * k)
        out = torch.cat([rbf(Xs[i:i + self.pred_batch], self.C, ls) @ B
                         for i in range(0, len(Xs), self.pred_batch)]).cpu().numpy()
        preds, j = [], 0
        for bt in betas:
            if bt is None:
                preds.append(None)
            else:
                preds.append(out[:, 3 * j:3 * j + 3] + self.y_mean); j += 1
        return preds

    # ---------------------------------------------------------------- interface
    def fit(self, train: BRDFData, val: BRDFData | None = None) -> dict:
        if val is None:
            raise ValueError("NystromKRRModel picks lengthscale / lambda on the validation set")
        t0 = time.perf_counter()
        hp = self.hparams
        rng = np.random.default_rng(hp["seed"])
        n, m = len(train), min(hp["n_centers"], len(train))
        X = self._t(train.features)
        self.y_mean = train.y.mean(0)
        Y = self._t(train.y - self.y_mean)
        self.C = X[torch.as_tensor(np.sort(rng.choice(n, m, replace=False)), device=self.device)]
        sel = torch.as_tensor(np.sort(rng.choice(n, hp["select_n"], replace=False)), device=self.device) \
            if n > hp["select_n"] else None
        Xv = self._t(val.features)

        table = []                                    # (lengthscale, lambda, val log-RMSE, stage)
        best = None
        for ls in hp["lengthscales"]:
            T = self._whitener(ls)
            H, c = self._accumulate(X if sel is None else X[sel], Y if sel is None else Y[sel], ls, T)
            betas = self._lambda_path(H, c, T, hp["lams"])
            del H
            for lam, beta, pv in zip(hp["lams"], betas, self._predict_many(Xv, betas, ls)):
                if pv is None:
                    continue
                v = log_rmse(pv, val.y)
                table.append((ls, lam, v, "subset" if sel is not None else "full", T.shape[1]))
                if best is None or v < best[0]:
                    best = (v, ls, lam, beta, T.shape[1])
        if best is None:
            raise np.linalg.LinAlgError("every lengthscale failed")
        _, ls, lam, beta, rank = best
        if sel is not None:
            # refit on every training point at the chosen lengthscale; re-pick lambda
            T = self._whitener(ls)
            rank = T.shape[1]
            H, c = self._accumulate(X, Y, ls, T)
            betas = self._lambda_path(H, c, T, hp["lams"])
            del H
            best = None
            for lam_, beta_, pv in zip(hp["lams"], betas, self._predict_many(Xv, betas, ls)):
                if pv is None:
                    continue
                v = log_rmse(pv, val.y)
                table.append((ls, lam_, v, "full", rank))
                if best is None or v < best[0]:
                    best = (v, lam_, beta_)
            _, lam, beta = best
        self.lengthscale, self.lam, self.beta, self.rank = ls, lam, beta, rank
        if self.ckpt_path:
            self.save(self.ckpt_path)
        return {"lengthscale": ls, "lam": lam, "rank": rank, "n_centers": m,
                "fit_time_s": time.perf_counter() - t0,
                "val_table": [[a, b_, round(c_, 6), d, r] for a, b_, c_, d, r in table]}

    @torch.no_grad()
    def predict(self, data: BRDFData) -> np.ndarray:
        Xs = self._t(data.features)
        out = [rbf(Xs[i:i + self.pred_batch], self.C, self.lengthscale) @ self.beta
               for i in range(0, len(Xs), self.pred_batch)]
        return torch.cat(out).double().cpu().numpy() + self.y_mean

    def storage_bytes(self) -> int:
        m = len(self.C)
        return (m * N_FEATURES + m * 3 + 3 + 2) * BYTES_F32

    def describe(self) -> dict:
        d = {k: v for k, v in self.hparams.items() if k not in ("lengthscales", "lams")}
        d.update(lengthscale=self.lengthscale, lam=self.lam, rank=self.rank)
        return d

    # ---------------------------------------------------------------- save / load (for rendering)
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"C": self.C.cpu(), "beta": self.beta.cpu(), "y_mean": self.y_mean,
                    "lengthscale": self.lengthscale, "lam": self.lam, "rank": self.rank,
                    "hparams": self.hparams}, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "NystromKRRModel":
        s = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(device=device, **s["hparams"])
        m.C, m.beta = m._t(s["C"].numpy()), m._t(s["beta"].numpy())
        m.y_mean, m.lengthscale, m.lam, m.rank = s["y_mean"], s["lengthscale"], s["lam"], s["rank"]
        return m
