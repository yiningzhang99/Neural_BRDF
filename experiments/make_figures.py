"""T8 / T10 / T11: build every summary figure and table from results/runs_*.csv.

    python experiments/make_figures.py

Outputs (results/figures/ and results/tables/):
    err_vs_n_small_<metric>.png    error vs training size, n in {128..1024}, mean ± sd over seeds
    err_vs_n_large_<metric>.png    MLP & GGX (and KRR if run) at 10k / 100k / all
    err_vs_storage_<material>.png  test log-RMSE vs storage bytes (log-log), MERL table as reference
    err_vs_storage_all.png         the three storage panels in one row (main-text figure)
    cross_material_n10k.png / tables/cross_material_n10k.*   GGX / KRR / MLP w64 at 10k on 12 materials
    summary_small.csv / .md        mean ± sd per method x material x n
    summary_main.csv / .md         method x material: log_rmse, linear_rmse, storage, train time
    summary_large.csv / .md        log-RMSE at 10k / 100k / all side by side, storage, train time
    gp/gp_selection_vs_n.png       GP: validation vs marginal-likelihood selection (03_gp_uncertainty.py)
    grazing_sensitivity_n1024.png  + tables/grazing_n1024.*: 05_grazing_sensitivity.py summary
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from brdf.common.config import load_common
from brdf.common.metrics import merl_table_bytes
from brdf.common.results import load_runs
from brdf.common.viz import METHOD_STYLE, VARIANT_LS, style_axes

METRIC_LABEL = {"log_rmse": "test RMSE, log(ε+f)", "linear_rmse": "test RMSE, linear f"}


def series_keys(df):
    """(method, variant) pairs in fixed method order."""
    order = list(METHOD_STYLE)
    keys = df[["method", "variant"]].drop_duplicates().values.tolist()
    return sorted(keys, key=lambda k: (order.index(k[0]) if k[0] in order else 99, str(k[1])))


def line_style(method, variant, variants_of_method):
    st = dict(METHOD_STYLE.get(method, {"color": "#666", "marker": "x", "ls": "-", "label": method}))
    if len(variants_of_method) > 1:
        st["ls"] = VARIANT_LS[variants_of_method.index(variant) % len(VARIANT_LS)]
        st["label"] = f"{st['label']} {variant}"
    return st


def plot_err_vs_n(df, materials, metric, out, title, xticks=None, xticklabels=None):
    fig, axes = plt.subplots(1, len(materials), figsize=(3.6 * len(materials), 3.0), squeeze=False)
    keys = series_keys(df)
    for ax, mat in zip(axes[0], materials):
        d = df[df.material == mat]
        for method, variant in keys:
            s = d[(d.method == method) & (d.variant == variant)]
            if s.empty:
                continue
            g = s.groupby("n_num")[metric].agg(["mean", "std"]).reset_index().sort_values("n_num")
            vlist = sorted(df[df.method == method].variant.unique().tolist())
            st = line_style(method, variant, vlist)
            ax.errorbar(g.n_num, g["mean"], yerr=g["std"].fillna(0), color=st["color"],
                        marker=st["marker"], ms=4, ls=st["ls"], lw=1.5, capsize=2, label=st["label"])
        ax.set_xscale("log"); log_yticks(ax)
        if xticks is not None:
            ax.set_xticks(xticks); ax.set_xticklabels(xticklabels)
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlim(xticks[0] / 1.4, xticks[-1] * 1.4)
        ax.set_title(mat); ax.set_xlabel("training points n")
        style_axes(ax)
    axes[0][0].set_ylabel(METRIC_LABEL[metric])
    seen = {}
    for ax in axes[0]:                       # legend from ALL panels, deduplicated, fixed order
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    labels, handles = list(seen), list(seen.values())
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 6), fontsize=7,
               bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle(title, y=1.14, fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def plot_err_vs_storage(df, mat, out):
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    storage_panel(ax, df, mat)
    ax.set_title(f"{mat}: accuracy vs storage")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def plot_err_vs_storage_all(df, materials, out):
    """The three storage panels side by side with one legend (main-text figure)."""
    fig, axes = plt.subplots(1, len(materials), figsize=(3.6 * len(materials), 3.0), squeeze=False)
    for ax, mat in zip(axes[0], materials):
        storage_panel(ax, df, mat)
        ax.set_title(mat)
    for ax in axes[0][1:]:
        ax.set_ylabel("")
    seen = {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen), loc="upper center", ncol=len(seen), fontsize=7,
               bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle("Accuracy vs storage (one point per model size and n, mean over seeds; lines join n = all)", y=1.14, fontsize=10)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def storage_panel(ax, df, mat):
    # GP has KRR's mean (same points), the hybrids have their own figure: leave them out here
    d = df[(df.material == mat) & ~df.method.isin(("gp", "ggx_mlp", "ggx_krr"))]
    for method in [m for m in METHOD_STYLE if m in d.method.unique()]:
        s = d[d.method == method].groupby(["variant", "n"]).agg(
            storage=("storage_bytes", "mean"), err=("log_rmse", "mean")).reset_index()
        st = METHOD_STYLE[method]
        ax.scatter(s.storage, s.err, color=st["color"], marker=st["marker"], s=28,
                   edgecolor="white", linewidth=0.8, label=st["label"], zorder=3)
        # all-data series: Nystrom over m, MLP over width (both n = all): join them to read the trade-off
        line = s[s.n == "all"].sort_values("storage") if method in ("nystrom", "mlp") else None
        if line is not None and len(line) > 1:
            ax.plot(line.storage, line.err, color=st["color"], lw=1, ls="-", zorder=2,
                    label=f"{st['label'].split(' (')[0]}, n = all")
    ax.axvline(merl_table_bytes(), color="#9c9c9c", ls="--", lw=1)
    ax.text(merl_table_bytes(), 1.0, " MERL table", rotation=90,
            va="top", ha="right", fontsize=7, color="#555", transform=ax.get_xaxis_transform())
    ax.set_xscale("log"); log_yticks(ax)
    ax.set_xlabel("storage (bytes, float32)"); ax.set_ylabel(METRIC_LABEL["log_rmse"])
    style_axes(ax)


# GP hyper-parameter selection rules (03_gp_uncertainty.py). All three are "GP", so they are told apart
# by dash + marker (and a legend), not by borrowing the other methods' hues.
SEL_STYLE = {
    "val": {"color": "#f2a600", "marker": "D", "ls": "-", "label": "validation error (grid)"},
    "evidence": {"color": "#555555", "marker": "s", "ls": "--", "label": "marginal likelihood (grid)"},
    "evidence_opt": {"color": "#9a6400", "marker": "^", "ls": ":", "label": "marginal likelihood (L-BFGS-B)"},
}


def plot_gp_selection(gp: pd.DataFrame, out: Path, materials=None):
    """Does the GP selection rule matter? Test error, +-2 sigma coverage and Spearman(std, |err|) vs n,
    one row per material, mean +- sd over seeds."""
    mats = [m for m in (materials or []) if m in gp.material.unique()] or sorted(gp.material.unique())
    fig, axes = plt.subplots(len(mats), 3, figsize=(10.2, 2.6 * len(mats)), squeeze=False)
    ns = sorted(gp.n.unique())
    for r, mat in enumerate(mats):
        for sel, st in SEL_STYLE.items():
            s = gp[(gp.selection == sel) & (gp.material == mat)]
            if s.empty:
                continue
            g = s.groupby("n").agg(err=("test_log_rmse", "mean"), err_sd=("test_log_rmse", "std"),
                                   cov=("coverage_2sigma", "mean"), cov_sd=("coverage_2sigma", "std"),
                                   rho=("spearman_std_abserr", "mean"),
                                   rho_sd=("spearman_std_abserr", "std")).reset_index()
            for ax, y in zip(axes[r], ("err", "cov", "rho")):
                ax.errorbar(g.n, g[y], yerr=g[f"{y}_sd"].fillna(0), color=st["color"], marker=st["marker"],
                            ms=4, ls=st["ls"], lw=1.5, capsize=2, label=st["label"])
        axes[r][1].axhline(0.9545, color="#9c9c9c", ls="--", lw=1)
        lo, hi = axes[r][1].get_ylim()
        axes[r][1].set_ylim(lo, max(hi, 0.965))
        axes[r][1].text(np.sqrt(ns[1] * ns[2]), 0.9545, "nominal 95.4%", va="bottom", ha="center",
                        fontsize=7, color="#555")
        for ax in axes[r]:
            ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            style_axes(ax)
            if r == len(mats) - 1:
                ax.set_xlabel("training points n")
        log_yticks(axes[r][0])
        axes[r][0].set_ylabel(f"{mat}\n{METRIC_LABEL['log_rmse']}", fontsize=8)
        axes[r][1].set_ylabel("test points inside ±2σ", fontsize=8)
        axes[r][2].set_ylabel("Spearman(σ, |error|)", fontsize=8)
        if r == 0:
            axes[r][0].set_title("accuracy"); axes[r][1].set_title("calibration")
            axes[r][2].set_title("does σ rank the errors?")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.985), frameon=False)
    fig.suptitle("GP: choice of hyper-parameter selection rule (mean ± sd over 3 seeds)", y=1.005, fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def grazing_summary(sens: pd.DataFrame, n: int) -> pd.DataFrame:
    """One row per material x method x variant: log-RMSE on all valid cells, then per threshold the
    main model on the filtered test set ('same') and a model refit on filtered data ('refit')."""
    s = sens[sens.n == n]
    rows = []
    for (mat, method, variant), d in s.groupby(["material", "method", "variant"], sort=False):
        mm, rf = d[d["mode"] == "main_model"], d[d["mode"] == "refit"]
        row = {"material": mat, "method": method, "variant": variant,
               "seeds": d.seed.nunique(), "all cells": mm.drop_duplicates("seed").log_rmse_full.mean()}
        for thr in sorted(d.threshold.unique()):
            frac = mm[mm.threshold == thr].test_frac_kept.mean()
            row[f"cos>{thr:g} kept"] = frac
            row[f"cos>{thr:g} same"] = mm[mm.threshold == thr].log_rmse.mean()
            row[f"cos>{thr:g} refit"] = rf[rf.threshold == thr].log_rmse.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_grazing(summ: pd.DataFrame, materials, out: Path, n: int):
    """Does dropping near-grazing cells change the ranking? One panel per material, log y."""
    thrs = sorted(float(c.split()[0][4:]) for c in summ.columns if c.endswith(" same"))
    fig, axes = plt.subplots(1, len(materials), figsize=(3.6 * len(materials), 3.0), squeeze=False)
    x = np.arange(len(thrs) + 1)
    for ax, mat in zip(axes[0], materials):
        d = summ[summ.material == mat]
        for _, r in d.iterrows():
            st = METHOD_STYLE.get(r.method, {"color": "#666", "marker": "x"})
            same = [r["all cells"]] + [r[f"cos>{t:g} same"] for t in thrs]
            refit = [r["all cells"]] + [r[f"cos>{t:g} refit"] for t in thrs]
            ax.plot(x, refit, color=st["color"], marker=st["marker"], ms=5, lw=1.5, ls="--", mfc="white")
            ax.plot(x, same, color=st["color"], marker=st["marker"], ms=5, lw=1.5, ls="-")
        kept = [1.0] + [d[f"cos>{t:g} kept"].mean() for t in thrs]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lab}\n({k:.0%} of test)" for lab, k in
                            zip(["all valid"] + [f"cos θi,θo > {t:g}" for t in thrs], kept)], fontsize=7)
        ax.set_xlim(-0.3, len(thrs) + 0.3)
        log_yticks(ax)
        ax.set_title(mat); style_axes(ax)
    axes[0][0].set_ylabel(METRIC_LABEL["log_rmse"])
    from matplotlib.lines import Line2D
    present = [m for m in METHOD_STYLE if m in summ.method.unique()]
    handles = [Line2D([], [], color=METHOD_STYLE[m]["color"], marker=METHOD_STYLE[m]["marker"], lw=1.5,
                      label=METHOD_STYLE[m]["label"]) for m in present]
    handles += [Line2D([], [], color="#555", lw=1.5, ls="-", label="same model, filtered test set"),
                Line2D([], [], color="#555", lw=1.5, ls="--", marker="o", mfc="white",
                       label="refit on filtered train/val/test")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=7,
               bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle(f"Grazing-angle sensitivity at n={n} (mean over seeds)", y=1.14, fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def write_table(df: pd.DataFrame, stem: Path, floatfmt=".4g"):
    df.to_csv(stem.with_suffix(".csv"), index=False)
    with open(stem.with_suffix(".md"), "w", encoding="utf-8") as f:
        try:
            f.write(df.to_markdown(index=False, floatfmt=floatfmt))      # needs `tabulate`
        except ImportError:
            f.write(df.to_string(index=False))


def log_yticks(ax):
    """Log y axis with a few labelled ticks (1, 1.5, 2, 3, 5, 7 x 10^k) and unlabelled minors."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3g"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


CROSS_METHODS = [("ggx", "default"), ("krr", "default"), ("mlp", "w64")]


def cross_material(df, materials, extra, figs, tabs, n=10000):
    """GGX / KRR (and MLP w64 if run) at n = 10k (1 seed) on the main and the extra materials.

    The MLP column is optional: it is shown only for the materials where it exists (the main
    three), so the figure and table work with GGX and KRR alone."""
    d = df[(df.n_num == n) & (df.seed == 0)]
    rows = []
    for group, mats in (("main", materials), ("extra", extra)):
        for m in mats:
            r = {"material": m, "set": group}
            for method, variant in CROSS_METHODS:
                v = d[(d.material == m) & (d.method == method) & (d.variant == variant)].log_rmse
                r[method] = float(v.iloc[0]) if len(v) else np.nan
            rows.append(r)
    t = pd.DataFrame(rows)
    t["ggx / krr"] = t.ggx / t.krr
    t = t.sort_values(["set", "ggx"], ascending=[False, True])
    write_table(t.rename(columns={"ggx": "GGX", "krr": "KRR", "mlp": "MLP w64"}), tabs / "cross_material_n10k",
                floatfmt=".3f")
    done = t.dropna(subset=["ggx", "krr"])
    if done.empty:
        return
    # dot plot: one row per material (sorted by GGX error), log x, one marker per method
    done = done.sort_values("ggx")
    methods = [(m, v) for m, v in CROSS_METHODS if done[m].notna().any()]
    cols = [m for m, _ in methods]
    fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(done) + 1.0))
    yy = np.arange(len(done))
    for y, lo, hi in zip(yy, done[cols].min(axis=1), done[cols].max(axis=1)):
        ax.plot([lo, hi], [y, y], color="#c8c8c8", lw=1, zorder=1)
    for method, variant in methods:
        st = METHOD_STYLE[method]
        ok = done[method].notna().to_numpy()
        lab = st["label"] + (" w64 (main only)" if method == "mlp" and not ok.all() else
                             " w64" if method == "mlp" else "")
        if method == "mlp":  # open marker so a coinciding KRR point stays visible
            ax.scatter(done[method][ok], yy[ok], facecolor="none", edgecolor=st["color"], marker=st["marker"],
                       s=60, linewidth=1.4, zorder=4, label=lab)
        else:
            ax.scatter(done[method][ok], yy[ok], color=st["color"], marker=st["marker"], s=34, zorder=3,
                       edgecolor="white", linewidth=0.8, label=lab)
    ax.set_yticks(yy)
    ax.set_yticklabels([m + (" *" if s == "main" else "") for m, s in zip(done.material, done.set)], fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("test RMSE, log(\u03b5+f)")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([0.03, 0.1, 0.3, 1.0]); ax.set_xticklabels(["0.03", "0.1", "0.3", "1"])
    ax.set_title("Cross-material check, n = 10k, 1 seed (* = main materials)", fontsize=9)
    style_axes(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.savefig(figs / "cross_material_n10k.png", bbox_inches="tight"); plt.close(fig)


def fmt_pm(m, s):
    return f"{m:.4g} ± {s:.2g}" if np.isfinite(s) else f"{m:.4g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-n-for-table", type=int, default=1024)
    args = ap.parse_args()
    cfg = load_common()
    res = Path(cfg["paths"]["results_dir"])
    figs, tabs = res / "figures", res / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    df = load_runs(res)
    if df.empty:
        raise SystemExit("no results yet")
    df["n"] = df["n"].astype(str)
    # numeric n: 'all' -> pool size of the material's split (~1.04M)
    from brdf.common.splits import load_split, split_path
    pool_sizes = {}
    for m in df.material.unique():
        p = split_path(cfg["paths"]["splits_dir"], m)
        pool_sizes[m] = len(load_split(p)["pool"]) if p.exists() else 1_036_216
    df["n_num"] = [pool_sizes[m] if n == "all" else float(n) for m, n in zip(df.material, df.n)]
    materials = [m for m in cfg["materials"] if m in df.material.unique()] or sorted(df.material.unique())
    # cross-material check: its own table / figure; every other output uses the main materials only
    extra = [m for m in cfg.get("extra_materials", []) if m in df.material.unique()]
    if extra:
        cross_material(df, materials, extra, figs, tabs)
    df = df[df.material.isin(materials)]

    hybrid = ("ggx_mlp", "ggx_krr")
    small = df[(df.n_num <= 1024) & ~df.method.isin(hybrid)]
    large = df[(df.n_num >= 10000) & (df.method != "nystrom")]
    prior = df[(df.n_num <= 1024) & df.method.isin(("ggx", "krr", "mlp") + hybrid)
               & df.variant.isin(("default", "w16", "w64"))]
    if prior.method.isin(hybrid).any():
        for metric in ("log_rmse", "linear_rmse"):
            plot_err_vs_n(prior, materials, metric, figs / f"err_vs_n_prior_{metric}.png",
                          "GGX prior + learned residual vs learner alone (MLP widths 16 and 64; mean ± sd, 3 seeds)",
                          [128, 256, 512, 1024], ["128", "256", "512", "1024"])
    for metric in ("log_rmse", "linear_rmse"):
        if not small.empty:
            plot_err_vs_n(small, materials, metric, figs / f"err_vs_n_small_{metric}.png",
                          "Small-sample regime (mean ± sd over 3 seeds)",
                          [128, 256, 512, 1024], ["128", "256", "512", "1024"])
        if not large.empty:
            plot_err_vs_n(large, materials, metric, figs / f"err_vs_n_large_{metric}.png",
                          "Large-sample regime (1 seed)",
                          [1e4, 1e5, 1.036e6], ["10k", "100k", "all"])
    for mat in materials:
        plot_err_vs_storage(df, mat, figs / f"err_vs_storage_{mat}.png")
    plot_err_vs_storage_all(df, materials, figs / "err_vs_storage_all.png")

    # tables
    agg = df.groupby(["material", "method", "variant", "n_num"]).agg(
        log_rmse=("log_rmse", "mean"), log_rmse_sd=("log_rmse", "std"),
        linear_rmse=("linear_rmse", "mean"), linear_rmse_sd=("linear_rmse", "std"),
        storage_bytes=("storage_bytes", "mean"), train_time_s=("train_time_s", "mean"),
        peak_mem_mb=("peak_mem_mb", "max"), seeds=("seed", "nunique")).reset_index()
    agg.to_csv(tabs / "summary_all.csv", index=False)
    main_tab = agg[agg.n_num == args.small_n_for_table].copy()
    main_tab["log_rmse"] = [fmt_pm(m, s) for m, s in zip(main_tab.log_rmse, main_tab.log_rmse_sd)]
    main_tab["linear_rmse"] = [fmt_pm(m, s) for m, s in zip(main_tab.linear_rmse, main_tab.linear_rmse_sd)]
    cols = ["material", "method", "variant", "log_rmse", "linear_rmse", "storage_bytes", "train_time_s"]
    main_tab[cols].to_csv(tabs / f"summary_n{args.small_n_for_table}.csv", index=False)
    with open(tabs / f"summary_n{args.small_n_for_table}.md", "w", encoding="utf-8") as f:
        try:
            f.write(main_tab[cols].to_markdown(index=False))      # needs `tabulate`
        except ImportError:
            f.write(main_tab[cols].to_string(index=False))

    # large-sample table: log-RMSE at 10k / 100k / all side by side (1 seed)
    big = agg[agg.n_num >= 10000].copy()
    if not big.empty:
        big["n"] = [{10000: "10k", 100000: "100k"}.get(int(v), "all") for v in big.n_num]
        piv = big.pivot_table(index=["material", "method", "variant"], columns="n", values="log_rmse")
        piv = piv[[c for c in ("10k", "100k", "all") if c in piv.columns]].add_prefix("log_rmse ")
        stor = big.groupby(["material", "method", "variant"]).storage_bytes.agg(["min", "max"])
        piv["storage_bytes"] = [f"{a:.0f}" if a == b else f"{a:.0f}–{b:.0f}" for a, b in stor.values]
        tt = big.pivot_table(index=["material", "method", "variant"], columns="n", values="train_time_s")
        piv["train_time_s (largest n)"] = tt.ffill(axis=1).iloc[:, -1]
        order = {m: i for i, m in enumerate(materials)}
        morder = {m: i for i, m in enumerate(METHOD_STYLE)}
        piv = piv.reset_index().sort_values(["material", "method", "variant"],
                                            key=lambda c: c.map(order) if c.name == "material"
                                            else c.map(morder) if c.name == "method" else c)
        write_table(piv, tabs / "summary_large")

    # GP selection rules (03_gp_uncertainty.py)
    gp_csv = res / "gp_uncertainty.csv"
    if gp_csv.exists():
        plot_gp_selection(pd.read_csv(gp_csv), figs / "gp" / "gp_selection_vs_n.png", materials)

    # grazing-angle sensitivity (05_grazing_sensitivity.py)
    sens_files = sorted((res / "sensitivity").glob("grazing_*.csv"))
    if sens_files:
        sens = pd.concat([pd.read_csv(f) for f in sens_files], ignore_index=True)
        n_s = args.small_n_for_table
        summ = grazing_summary(sens, n_s)
        if not summ.empty:
            mats_s = [m for m in materials if m in summ.material.unique()]
            summ = summ.sort_values(["material", "method"], key=lambda c: c.map(
                {m: i for i, m in enumerate(mats_s if c.name == "material" else METHOD_STYLE)}))
            write_table(summ, tabs / f"grazing_n{n_s}", floatfmt=".3f")
            plot_grazing(summ, mats_s, figs / f"grazing_sensitivity_n{n_s}.png", n_s)
    print(f"figures -> {figs}\ntables  -> {tabs}")


if __name__ == "__main__":
    main()
