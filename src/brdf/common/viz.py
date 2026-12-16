"""Plots shared by all experiments: BRDF slices, theta_h–theta_d heatmaps, error maps.

All plots work on FULL-grid arrays of shape (N_TH, N_TD, N_PD, 3) (linear f, NaN where invalid),
so ground truth and any model's prediction are plotted the same way.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import merl_io

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 9})
CH = ("R", "G", "B")
CH_COLORS = ("#d62728", "#2ca02c", "#1f77b4")


def to_grid(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(N_TOTAL,3) flat values + validity mask -> (90,90,180,3) grid with NaN at invalid cells."""
    g = np.where(valid[:, None], values, np.nan)
    return g.reshape(merl_io.N_TH, merl_io.N_TD, merl_io.N_PD, 3)


def theta_h_axis_deg() -> np.ndarray:
    return np.degrees(merl_io.theta_h_from_index(np.arange(merl_io.N_TH)))


def theta_d_axis_deg() -> np.ndarray:
    return np.degrees(merl_io.theta_d_from_index(np.arange(merl_io.N_TD)))


def plot_theta_h_curves(grids: dict, out: str | Path, td_idx=(5, 45, 80), pd_idx: int = 90,
                        title: str = "", channel: int = 1, styles: dict | None = None):
    """f vs theta_h (log y) for a few theta_d, fixed phi_d. grids: {label: grid}.
    styles: optional {label: dict(color=..., ls=...)}; the first entry is drawn solid & thicker."""
    th = theta_h_axis_deg()
    fig, axes = plt.subplots(1, len(td_idx), figsize=(3.4 * len(td_idx), 2.8), sharey=True)
    for ax, ti in zip(np.atleast_1d(axes), td_idx):
        for k, (label, g) in enumerate(grids.items()):
            st = {"lw": 1.6 if k == 0 else 1.1, "ls": "-" if k == 0 else "--"}
            st.update((styles or {}).get(label, {}))
            ax.semilogy(th, g[:, ti, pd_idx, channel], label=label, **st)
        td = np.degrees(merl_io.theta_d_from_index(ti))
        ax.set_title(f"θd≈{td:.0f}°, φd≈{np.degrees(merl_io.phi_d_from_index(pd_idx)):.0f}°")
        ax.set_xlabel("θh (deg)")
    np.atleast_1d(axes)[0].set_ylabel(f"f ({CH[channel]})")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(title, y=1.04)
    _save(fig, out)


def plot_heatmap(grid: np.ndarray, out: str | Path, pd_idx: int = 90, title: str = "",
                 channel: int = 1, vmin=None, vmax=None, cmap="magma", label="log10 f"):
    """theta_h (x) – theta_d (y) plane at fixed phi_d, log10 colour scale."""
    z = np.log10(np.clip(grid[:, :, pd_idx, channel], 1e-6, None)).T
    th, td = theta_h_axis_deg(), theta_d_axis_deg()
    fig, ax = plt.subplots(figsize=(4, 3.2))
    im = ax.pcolormesh(th, td, z, shading="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label=label)
    ax.set_xlabel("θh (deg)"); ax.set_ylabel("θd (deg)")
    ax.set_title(title or f"φd≈{np.degrees(merl_io.phi_d_from_index(pd_idx)):.0f}°")
    _save(fig, out)


def plot_error_map(err_grid: np.ndarray, out: str | Path, pd_idx: int = 90, title: str = "",
                   vmax: float | None = None):
    """|log error| averaged over RGB on the theta_h–theta_d plane."""
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)   # all-NaN invalid cells
        z = np.nanmean(np.abs(err_grid[:, :, pd_idx, :]), axis=-1).T
    th, td = theta_h_axis_deg(), theta_d_axis_deg()
    fig, ax = plt.subplots(figsize=(4, 3.2))
    im = ax.pcolormesh(th, td, z, shading="nearest", cmap="viridis", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, label="|log error|")
    ax.set_xlabel("θh (deg)"); ax.set_ylabel("θd (deg)"); ax.set_title(title)
    _save(fig, out)


def _save(fig, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------ method styles (results figures)
# Colours = first four slots of the validated categorical palette (dataviz reference instance),
# in FIXED order per method; every method also has its own marker + line style, so identity is
# never carried by colour alone (colour-blind / greyscale print safe).
METHOD_STYLE = {
    "ggx": {"color": "#257de0", "marker": "s", "ls": "-", "label": "GGX (analytic)"},
    "ggx2": {"color": "#0b3d91", "marker": "v", "ls": "--", "label": "GGX, 2 lobes"},
    "mlp": {"color": "#f47230", "marker": "o", "ls": "-", "label": "MLP"},
    "krr": {"color": "#00b894", "marker": "^", "ls": "-", "label": "KRR (RBF)"},
    "gp": {"color": "#f2a600", "marker": "D", "ls": ":", "label": "GP"},
    "nystrom": {"color": "#7b4fc9", "marker": "h", "ls": "-", "label": "Nyström KRR"},
    # hybrids: a darker shade of the learner's hue, own marker
    "ggx_mlp": {"color": "#b03a12", "marker": "P", "ls": "-", "label": "GGX + MLP residual"},
    "ggx_krr": {"color": "#00695c", "marker": "X", "ls": "-", "label": "GGX + KRR residual"},
}
VARIANT_LS = ["-", "--", "-.", ":"]       # e.g. MLP widths 16 / 32 / 64 share orange, differ in dash


def style_axes(ax):
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
