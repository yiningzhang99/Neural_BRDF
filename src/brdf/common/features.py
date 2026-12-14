"""Unified input encoding shared by every learned model (tasks.md §3.2).

Input angles (radians), Rusinkiewicz half/difference parameterization:
    theta_h in [0, pi/2], theta_d in [0, pi/2], phi_d in [0, pi)

Encoding (4 features):
    theta_h_warped = sqrt(theta_h / (pi/2))   in [0, 1]   (same sqrt warp MERL uses for its index,
                                                          so the specular peak gets resolution)
    theta_d_norm   = theta_d / (pi/2)         in [0, 1]
    sin(K * phi_d), cos(K * phi_d)            in [-1, 1]

K = 2 because MERL stores phi_d only on [0, pi): by reciprocity f(phi_d) = f(phi_d + pi),
so the BRDF is pi-periodic in phi_d and sin/cos(2 phi_d) is continuous across the wrap.
(Verified against BRDFRead.cpp, which folds phi_d < 0 by adding pi.)
"""
from __future__ import annotations

import numpy as np

PHI_K = 2
FEATURE_NAMES = ("theta_h_warped", "theta_d_norm", "sin2phi_d", "cos2phi_d")
N_FEATURES = len(FEATURE_NAMES)


def encode(angles: np.ndarray) -> np.ndarray:
    """angles: (N, 3) [theta_h, theta_d, phi_d] in radians -> (N, 4) float32 features."""
    th, td, pd = angles[:, 0], angles[:, 1], angles[:, 2]
    out = np.empty((angles.shape[0], N_FEATURES), dtype=np.float32)
    out[:, 0] = np.sqrt(np.clip(th, 0.0, None) / (np.pi / 2))
    out[:, 1] = td / (np.pi / 2)
    out[:, 2] = np.sin(PHI_K * pd)
    out[:, 3] = np.cos(PHI_K * pd)
    return out


def to_log(f: np.ndarray, eps: float) -> np.ndarray:
    return np.log(eps + f)


def from_log(y: np.ndarray, eps: float) -> np.ndarray:
    """Inverse of to_log, clipped at 0 (a BRDF is non-negative)."""
    return np.clip(np.exp(y) - eps, 0.0, None)
