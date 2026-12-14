"""MERL BRDF reading and angle conventions — a line-by-line port of the official BRDFRead.cpp
(shipped in the Zenodo archive, copied to data/merl_code/BRDFRead.cpp by 00_download_merl.py).

Facts verified against BRDFRead.cpp:
  * file = 3 x int32 dims (product must be 90*90*180 = 1,458,000), then 3*n float64 values;
  * channel-major: all R, then all G, then all B;
  * per-channel scales  R 1/1500,  G 1.15/1500,  B 1.66/1500;
  * flat index  ind = phi_d_idx + 180 * (theta_d_idx + 90 * theta_h_idx)
    (phi_d fastest, theta_h slowest)  ->  per channel a C-order (90, 90, 180) array;
  * theta_h index is NON-linear:  idx = floor( sqrt( theta_h_deg * 90 ) )   (theta_h_deg in [0, 90])
    i.e. bin i covers theta_h_deg in [i^2/90, (i+1)^2/90);
  * theta_d index  = floor(theta_d / (pi/2) * 90)   -> 1 degree bins;
  * phi_d index    = floor(phi_d / pi * 180), with phi_d < 0 folded by +pi (reciprocity),
    so only [0, pi) is stored and the BRDF is pi-periodic in phi_d;
  * below-horizon cells are stored as negative values ("Below horizon." in lookup_brdf_val).

Our grid -> angle convention (not specified by MERL; we choose BIN CENTRES so that
angles_to_index(grid_angles()) is exactly the identity):
    theta_h_deg(i) = (i + 0.5)^2 / 90,   theta_d_deg(j) = j + 0.5,   phi_d_deg(k) = k + 0.5
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

N_TH, N_TD, N_PD = 90, 90, 180
N_TOTAL = N_TH * N_TD * N_PD                  # 1,458,000
SCALES = np.array([1.0 / 1500.0, 1.15 / 1500.0, 1.66 / 1500.0])


# ------------------------------------------------------------------ file I/O
def read_merl(path: str | Path) -> np.ndarray:
    """Return the scaled BRDF table, shape (N_TOTAL, 3), float64, flat index as in BRDFRead.cpp.
    Invalid (below-horizon) cells keep their negative values; use valid_mask()."""
    with open(path, "rb") as f:
        dims = np.fromfile(f, dtype="<i4", count=3)
        n = int(np.prod(dims))
        if n != N_TOTAL:
            raise ValueError(f"{path}: dims {dims.tolist()} (product {n}) != {N_TOTAL}")
        data = np.fromfile(f, dtype="<f8", count=3 * n)
    if data.size != 3 * n:
        raise ValueError(f"{path}: truncated file ({data.size} of {3 * n} values)")
    return data.reshape(3, n).T * SCALES[None, :]


# ------------------------------------------------------------------ index <-> angle
def theta_h_from_index(i):
    return np.radians((np.asarray(i, dtype=np.float64) + 0.5) ** 2 / N_TH)


def theta_d_from_index(j):
    return np.radians(np.asarray(j, dtype=np.float64) + 0.5) * (90.0 / N_TD)


def phi_d_from_index(k):
    return np.radians(np.asarray(k, dtype=np.float64) + 0.5) * (180.0 / N_PD)


def theta_h_index(theta_h):
    th = np.asarray(theta_h, dtype=np.float64)
    deg = th / (np.pi / 2) * N_TH
    idx = np.floor(np.sqrt(np.clip(deg * N_TH, 0.0, None))).astype(np.int64)
    idx = np.where(th <= 0.0, 0, idx)
    return np.clip(idx, 0, N_TH - 1)


def theta_d_index(theta_d):
    idx = np.floor(np.asarray(theta_d, dtype=np.float64) / (np.pi / 2) * N_TD).astype(np.int64)
    return np.clip(idx, 0, N_TD - 1)


def phi_d_index(phi_d):
    p = np.asarray(phi_d, dtype=np.float64)
    p = np.where(p < 0.0, p + np.pi, p)
    idx = np.floor(p / np.pi * N_PD).astype(np.int64)
    return np.clip(idx, 0, N_PD - 1)


def angles_to_index(theta_h, theta_d, phi_d):
    return phi_d_index(phi_d) + N_PD * (theta_d_index(theta_d) + N_TD * theta_h_index(theta_h))


@lru_cache(maxsize=1)
def grid_angles() -> np.ndarray:
    """(N_TOTAL, 3) [theta_h, theta_d, phi_d] (radians) of every cell, in flat-index order."""
    th, td, pd = np.meshgrid(theta_h_from_index(np.arange(N_TH)), theta_d_from_index(np.arange(N_TD)),
                             phi_d_from_index(np.arange(N_PD)), indexing="ij")
    a = np.stack([th.ravel(), td.ravel(), pd.ravel()], axis=1)
    a.setflags(write=False)
    return a


def lookup(table: np.ndarray, theta_h, theta_d, phi_d) -> np.ndarray:
    """Value(s) at given half/diff angles (nearest-bin lookup, exactly like the official code)."""
    return table[angles_to_index(theta_h, theta_d, phi_d)]


# ------------------------------------------------------------------ geometry
def _rot_y(v: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotate vectors v (N,3) about the y axis (BRDFRead.cpp rotate_vector with bi_normal)."""
    c, s = np.cos(ang), np.sin(ang)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    return np.stack([x * c + z * s, y, -x * s + z * c], axis=1)


def _rot_z(v: np.ndarray, ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    return np.stack([x * c - y * s, x * s + y * c, z], axis=1)


def half_diff_to_in_out(angles: np.ndarray, phi_h: float = 0.0):
    """Inverse of std_coords_to_half_diff_coords (isotropic: phi_h = 0).
    diff = Ry(-theta_h) Rz(-phi_h) wi  =>  wi = Rz(phi_h) Ry(theta_h) diff,  wo = 2 (wi.h) h - wi."""
    th, td, pd = angles[:, 0], angles[:, 1], angles[:, 2]
    d = np.stack([np.sin(td) * np.cos(pd), np.sin(td) * np.sin(pd), np.cos(td)], axis=1)
    ph = np.full_like(th, phi_h)
    wi = _rot_z(_rot_y(d, th), ph)
    h = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=1)
    wo = 2.0 * np.sum(wi * h, axis=1, keepdims=True) * h - wi
    return wi, wo


def in_out_to_half_diff(wi: np.ndarray, wo: np.ndarray) -> np.ndarray:
    """Vectorized std_coords_to_half_diff_coords; returns [theta_h, theta_d, phi_d] with phi_d
    folded into [0, pi) like phi_d_index does."""
    h = wi + wo
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    th = np.arccos(np.clip(h[:, 2], -1, 1))
    ph = np.arctan2(h[:, 1], h[:, 0])
    d = _rot_y(_rot_z(wi, -ph), -th)
    td = np.arccos(np.clip(d[:, 2], -1, 1))
    pd = np.arctan2(d[:, 1], d[:, 0])
    pd = np.where(pd < 0, pd + np.pi, pd)
    return np.stack([th, td, pd], axis=1)


# ------------------------------------------------------------------ validity
def valid_mask(table: np.ndarray, angles: np.ndarray | None = None, min_cos: float = 0.0) -> np.ndarray:
    """True where all channels are > 0 (MERL flags below-horizon cells with negatives) and,
    if angles are given, both directions are above min_cos."""
    ok = np.all(table > 0.0, axis=1)
    if angles is not None:
        wi, wo = half_diff_to_in_out(angles)
        ok &= (wi[:, 2] > min_cos) & (wo[:, 2] > min_cos)
    return ok
