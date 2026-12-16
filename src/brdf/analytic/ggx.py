"""Isotropic GGX microfacet BRDF + Lambert diffuse (the analytic baseline).

    f(wi, wo) = kd / pi  +  ks * D(h) * G(wi, wo) * F(wi·h) / (4 cos_i cos_o)

    D  (GGX / Trowbridge-Reitz):  alpha^2 / (pi * (cos_h^2 (alpha^2 - 1) + 1)^2)
    G  (separable Smith-GGX):     G1(i) G1(o),  G1(v) = 2 cos_v / (cos_v + sqrt(alpha^2 + (1-alpha^2) cos_v^2))
    F  (Schlick):                 F0 + (1 - F0) (1 - cos_d)^5,   cos_d = wi·h = cos(theta_d)

Parameters (8 floats): kd (RGB), ks (RGB), alpha, F0.

Multi-lobe variant (GGX2, Ngan et al. 2005 fit two-lobe microfacet models to MERL): one Lambert term
plus L specular lobes, each with its own ks (RGB), alpha and F0, so 3 + 5 L floats:

    f = kd / pi + sum_l ks_l * D_l G_l F_l / (4 cos_i cos_o)

Layout: [kd(3), ks_1(3), alpha_1, F0_1, ks_2(3), alpha_2, F0_2, ...]. L = 1 is the model above.

Grazing angles: G1(v)/cos_v = 2 / (cos_v + sqrt(...)) is finite as cos_v -> 0, so we evaluate
the specular term in that cancelled form; no extra masking beyond the shared validity mask
(cos_i, cos_o > min_cos) is needed.
"""
from __future__ import annotations

import numpy as np

N_PARAMS = 8
PARAM_NAMES = ("kd_r", "kd_g", "kd_b", "ks_r", "ks_g", "ks_b", "alpha", "F0")


def n_params(n_lobes: int = 1) -> int:
    return 3 + 5 * n_lobes


def n_lobes_of(params: np.ndarray) -> int:
    return (len(params) - 3) // 5


def param_names(n_lobes: int = 1) -> tuple:
    if n_lobes == 1:
        return PARAM_NAMES
    names = ["kd_r", "kd_g", "kd_b"]
    for l in range(1, n_lobes + 1):
        names += [f"ks{l}_r", f"ks{l}_g", f"ks{l}_b", f"alpha{l}", f"F0_{l}"]
    return tuple(names)


def cosines(wi: np.ndarray, wo: np.ndarray):
    """cos_i, cos_o, cos_h (h·n), cos_d (wi·h) from unit direction vectors."""
    h = wi + wo
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    cos_i = wi[:, 2]
    cos_o = wo[:, 2]
    cos_h = h[:, 2]
    cos_d = np.sum(wi * h, axis=1)
    return cos_i, cos_o, cos_h, cos_d


def _lobe(alpha, f0, ci, co, ch, cd) -> np.ndarray:
    """D G F / (4 cos_i cos_o) of one GGX lobe, (N,)."""
    a2 = alpha * alpha
    denom = ch * ch * (a2 - 1.0) + 1.0
    D = a2 / (np.pi * denom * denom)
    # G1(v)/cos_v  (cancels the 1/(4 cos_i cos_o) up to the factor 4 below)
    gi = 2.0 / (ci + np.sqrt(a2 + (1.0 - a2) * ci * ci))
    go = 2.0 / (co + np.sqrt(a2 + (1.0 - a2) * co * co))
    F = f0 + (1.0 - f0) * (1.0 - cd) ** 5
    return D * gi * go * F / 4.0


def ggx_eval(params: np.ndarray, cos_i, cos_o, cos_h, cos_d) -> np.ndarray:
    """Linear BRDF value, (N, 3). params = [kd(3), then per lobe ks(3), alpha, F0] (physical)."""
    kd = params[0:3]
    ci = np.clip(cos_i, 0.0, 1.0)
    co = np.clip(cos_o, 0.0, 1.0)
    ch = np.clip(cos_h, 0.0, 1.0)
    cd = np.clip(cos_d, 0.0, 1.0)
    out = kd[None, :] / np.pi
    for l in range(n_lobes_of(params)):
        ks, alpha, f0 = params[3 + 5 * l: 6 + 5 * l], params[6 + 5 * l], params[7 + 5 * l]
        out = out + ks[None, :] * _lobe(alpha, f0, ci, co, ch, cd)[:, None]
    return out


# ------------------------------------------------ unconstrained <-> physical parameters
def _sigmoid(t):
    return 1.0 / (1.0 + np.exp(-t))


def _logit(u):
    u = np.clip(u, 1e-6, 1 - 1e-6)
    return np.log(u / (1 - u))


def to_physical(theta: np.ndarray, alpha_max: float | None = None) -> np.ndarray:
    """theta = [log kd(3), then per lobe: log ks(3), log alpha, logit F0].

    With alpha_max, alpha = alpha_max * sigmoid(theta) instead of exp(theta), i.e. roughness is
    kept in (0, alpha_max). The two-lobe model needs this: unbounded, its second lobe runs to
    alpha ~ 1e7 with ks ~ 1e30, a non-physical grazing-only term that overfits small n.
    """
    p = np.exp(theta)                                  # kd, ks, alpha
    f0_idx = np.arange(7, len(theta), 5)
    p[f0_idx] = _sigmoid(theta[f0_idx])
    if alpha_max is not None:
        a_idx = np.arange(6, len(theta), 5)
        p[a_idx] = alpha_max * _sigmoid(theta[a_idx])
    return p


def to_unconstrained(p: np.ndarray, alpha_max: float | None = None) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    t = np.log(np.maximum(p, 1e-12))
    f0_idx = np.arange(7, len(p), 5)
    t[f0_idx] = _logit(p[f0_idx])
    if alpha_max is not None:
        a_idx = np.arange(6, len(p), 5)
        t[a_idx] = _logit(p[a_idx] / alpha_max)
    return t
