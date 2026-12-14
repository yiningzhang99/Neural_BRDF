"""T8 / T10 / T11: build every summary figure and table from results/runs_*.csv.

    python experiments/make_figures.py

Outputs (results/figures/ and results/tables/):
    err_vs_n_small_<metric>.png    error vs training size, n in {128..1024}, mean ± sd over seeds
    err_vs_n_large_<metric>.png    MLP & GGX (and KRR if run) at 10k / 100k / all
    err_vs_storage_<material>.png  test log-RMSE vs storage bytes (log-log), MERL table as reference
    summary_small.csv / .md        mean ± sd per method x material x n
    summary_main.csv / .md         method x material: log_rmse, linear_rmse, storage, train time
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
        ax.set_xscale("log"); ax.set_yscale("log")
        if xticks is not None:
            ax.set_xticks(xticks); ax.set_xticklabels(xticklabels)
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlim(xticks[0] / 1.4, xticks[-1] * 1.4)
        fmt = matplotlib.ticker.FormatStrFormatter("%.3g")
        ax.yaxis.set_major_formatter(fmt); ax.yaxis.set_minor_formatter(fmt)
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
    d = df[df.material == mat]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for method in [m for m in METHOD_STYLE if m in d.method.unique()]:
        s = d[d.method == method].groupby(["variant", "n"]).agg(
            storage=("storage_bytes", "mean"), err=("log_rmse", "mean")).reset_index()
        st = METHOD_STYLE[method]
        ax.scatter(s.storage, s.err, color=st["color"], marker=st["marker"], s=28,
                   edgecolor="white", linewidth=0.8, label=st["label"], zorder=3)
    ax.axvline(merl_table_bytes(), color="#9c9c9c", ls="--", lw=1)
    ax.text(merl_table_bytes(), 1.0, " MERL table", rotation=90,
            va="top", ha="right", fontsize=7, color="#555", transform=ax.get_xaxis_transform())
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("storage (bytes, float32)"); ax.set_ylabel(METRIC_LABEL["log_rmse"])
    ax.set_title(f"{mat}: accuracy vs storage"); style_axes(ax)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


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

    small = df[df.n_num <= 1024]
    large = df[df.n_num >= 10000]
    for metric in ("log_rmse", "linear_rmse"):
        if not small.empty:
            plot_err_vs_n(small, materials, metric, figs / f"err_vs_n_small_{metric}.png",
                          "Small-sample regime (mean ± sd over 3 seeds)",
                          [128, 256, 512, 1024], ["128", "256", "512", "1024"])
        if not large.empty:
            plot_err_vs_n(large, materials, metric, figs / f"err_vs_n_large_{metric}.png",
                          "Large-sample regime (MLP & GGX; 1 seed)",
                          [1e4, 1e5, 1.036e6], ["10k", "100k", "all"])
    for mat in materials:
        plot_err_vs_storage(df, mat, figs / f"err_vs_storage_{mat}.png")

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
    print(f"figures -> {figs}\ntables  -> {tabs}")


if __name__ == "__main__":
    main()
