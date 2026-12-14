"""Isotropic GGX microfacet BRDF + Lambert diffuse (the analytic baseline).

    f(wi, wo) = kd / pi  +  ks * D(h) * G(wi, wo) * F(wi·h) / (4 cos_i cos_o)

    D  (GGX / Trowbridge-Reitz):  alpha^2 / (pi * (cos_h^2 (alpha^2 - 1) + 1)^2)
    G  (separable Smith-GGX):     G1(i) G1(o),  G1(v) = 2 cos_v / (cos_v + sqrt(alpha^2 + (1-alpha^2) cos_v^2))
    F  (Schlick):                 F0 + (1 - F0) (1 - cos_d)^5,   cos_d = wi·h = cos(theta_d)

Parameters (8 floats): kd (RGB), ks (RGB), alpha, F0.

Grazing angles: G1(v)/cos_v = 2 / (cos_v + sqrt(...)) is finite as cos_v -> 0, so we evaluate
the specular term in that cancelled form; no extra masking beyond the shared validity mask
(cos_i, cos_o > min_cos) is needed.
"""
from __future__ import annotations

import numpy as np

N_PARAMS = 8
PARAM_NAMES = ("kd_r", "kd_g", "kd_b", "ks_r", "ks_g", "ks_b", "alpha", "F0")


def cosines(wi: np.ndarray, wo: np.ndarray):
    """cos_i, cos_o, cos_h (h·n), cos_d (wi·h) from unit direction vectors."""
    h = wi + wo
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    cos_i = wi[:, 2]
    cos_o = wo[:, 2]
    cos_h = h[:, 2]
    cos_d = np.sum(wi * h, axis=1)
    return cos_i, cos_o, cos_h, cos_d


def ggx_eval(params: np.ndarray, cos_i, cos_o, cos_h, cos_d) -> np.ndarray:
    """Linear BRDF value, (N, 3). params = [kd(3), ks(3), alpha, F0] (physical, positive)."""
    kd, ks = params[0:3], params[3:6]
    alpha, f0 = params[6], params[7]
    a2 = alpha * alpha
    ci = np.clip(cos_i, 0.0, 1.0)
    co = np.clip(cos_o, 0.0, 1.0)
    ch = np.clip(cos_h, 0.0, 1.0)
    cd = np.clip(cos_d, 0.0, 1.0)

    denom = ch * ch * (a2 - 1.0) + 1.0
    D = a2 / (np.pi * denom * denom)
    # G1(v)/cos_v  (cancels the 1/(4 cos_i cos_o) up to the factor 4 below)
    gi = 2.0 / (ci + np.sqrt(a2 + (1.0 - a2) * ci * ci))
    go = 2.0 / (co + np.sqrt(a2 + (1.0 - a2) * co * co))
    F = f0 + (1.0 - f0) * (1.0 - cd) ** 5
    spec = D * gi * go * F / 4.0                      # (N,)
    return kd[None, :] / np.pi + ks[None, :] * spec[:, None]


# ------------------------------------------------ unconstrained <-> physical parameters
def to_physical(theta: np.ndarray) -> np.ndarray:
    """theta = [log kd(3), log ks(3), log alpha, logit F0]."""
    p = np.empty(N_PARAMS)
    p[0:6] = np.exp(theta[0:6])
    p[6] = np.exp(theta[6])
    p[7] = 1.0 / (1.0 + np.exp(-theta[7]))
    return p


def to_unconstrained(p: np.ndarray) -> np.ndarray:
    t = np.empty(N_PARAMS)
    t[0:6] = np.log(np.maximum(p[0:6], 1e-12))
    t[6] = np.log(p[6])
    f0 = np.clip(p[7], 1e-6, 1 - 1e-6)
    t[7] = np.log(f0 / (1 - f0))
    return t
