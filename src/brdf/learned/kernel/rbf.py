"""RBF kernel shared by KRR and GP (torch, CPU or GPU, float64 by default).

    k(x, x') = exp( -||x - x'||^2 / (2 * lengthscale^2) )      (unit amplitude)

The amplitude is handled by the GP (sigma_f^2); KRR only needs the ratio lambda.
"""
from __future__ import annotations

import torch


def sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return d.clamp_min_(0.0)


def rbf(a: torch.Tensor, b: torch.Tensor, lengthscale: float) -> torch.Tensor:
    d = sqdist(a, b)
    return d.mul_(-0.5 / lengthscale**2).exp_()


def rbf_gram_plus_diag(x: torch.Tensor, lengthscale: float, diag: float, block: int | None = None) -> torch.Tensor:
    """K(x, x) + diag * I, built in row blocks to keep temporaries small for large n.

    Default block: about 2^25 entries (256 MB in float64) per temporary, so at n = 100k the
    temporaries add ~1 GB to the 74.5 GiB Gram matrix instead of ~13 GB with 8192-row blocks.
    """
    n = len(x)
    if block is None:
        block = max(64, min(8192, 2**25 // max(n, 1)))
    K = torch.empty((n, n), dtype=x.dtype, device=x.device)
    for i in range(0, n, block):
        K[i:i + block] = rbf(x[i:i + block], x, lengthscale)
    K.diagonal().add_(diag)
    return K
