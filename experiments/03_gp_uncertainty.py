"""T9: does the GP posterior std flag where the reconstruction is wrong?

    python experiments/03_gp_uncertainty.py                       # settings from configs/learned/gp.yaml
    python experiments/03_gp_uncertainty.py --materials nickel --sizes 256 1024

For each (n, seed), over the SAME (lengthscale, lambda) grid as KRR, two hyper-parameter choices:
    val       : lowest validation log-RMSE        (identical to KRR's choice)
    evidence  : highest log marginal likelihood   (pure Bayesian choice, no validation data)
Reports test log-RMSE, Spearman(std, |error|), ±2σ coverage, and checks GP mean == KRR prediction.
Writes results/gp_uncertainty.csv (rows of the materials run here replace their old rows; other
materials are kept) and figures in results/figures/gp/.
"""
import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brdf.common import merl_io, viz
from brdf.common.config import get_device, load_experiment
from brdf.common.dataset import Material
from brdf.common.metrics import gp_uncertainty, log_rmse
from brdf.common.results import append_log
from brdf.learned.kernel.gp import GPModel
from brdf.learned.kernel.krr import KRRModel


def slice_data(mat: Material, pd_idx=90):
    """All valid cells on the phi_d = pd_idx plane (for maps)."""
    th, td = np.meshgrid(np.arange(merl_io.N_TH), np.arange(merl_io.N_TD), indexing="ij")
    flat = (pd_idx + merl_io.N_PD * (td + merl_io.N_TD * th)).ravel()
    flat = flat[mat.valid[flat]]
    return mat.take(flat)


def plane(values, data, pd_idx=90):
    g = np.full((merl_io.N_TH, merl_io.N_TD), np.nan)
    th_i = data.idx // (merl_io.N_PD * merl_io.N_TD)
    td_i = (data.idx // merl_io.N_PD) % merl_io.N_TD
    g[th_i, td_i] = values
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/learned/gp.yaml")
    ap.add_argument("--materials", nargs="*")
    ap.add_argument("--sizes", nargs="*", type=int)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    device = get_device(args.device)
    sizes = args.sizes or cfg["sizes"]
    grid = list(itertools.product(cfg["grid"]["lengthscale"], cfg["grid"]["lam"]))
    res_dir = Path(cfg["paths"]["results_dir"])
    fig_dir = res_dir / "figures" / "gp"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for mat_name in args.materials or cfg["materials"]:
        run_material(mat_name, cfg, sizes, grid, device, res_dir, fig_dir)


def run_material(mat_name, cfg, sizes, grid, device, res_dir, fig_dir):
    mat = Material(mat_name, cfg)
    val, test = mat.val(), mat.test()
    rows = []
    for n in sizes:
        for seed in cfg["seeds"]:
            train = mat.train(n, seed)
            cands = []
            for ls, lam in grid:
                m = GPModel(lengthscale=ls, lam=lam, device=device, dtype=cfg["fixed"]["dtype"])
                try:
                    m.fit(train)
                except np.linalg.LinAlgError:
                    continue
                cands.append((log_rmse(m.predict(val), val.y), m.log_marginal_likelihood(), ls, lam, m))
            picks = {"val": min(cands, key=lambda c: c[0]), "evidence": max(cands, key=lambda c: c[1])}
            # continuous type-II ML, started from the best grid point by evidence
            _, _, ls0, lam0, _ = picks["evidence"]
            m_opt, res = GPModel.fit_by_evidence(train, ls0, lam0, device=device, dtype=cfg["fixed"]["dtype"])
            ls_o, lam_o = m_opt.hparams["lengthscale"], m_opt.hparams["lam"]
            picks["evidence_opt"] = (log_rmse(m_opt.predict(val), val.y), m_opt.log_marginal_likelihood(),
                                     ls_o, lam_o, m_opt)
            if not res.success:
                print(f"   (L-BFGS-B: {res.message})")
            for how, (v, lml, ls, lam, m) in picks.items():
                mean, std = m.predict_with_std(test, predictive=True)
                _, std_lat = m.predict_with_std(test, predictive=False)
                krr = KRRModel(lengthscale=ls, lam=lam, device=device); krr.fit(train)
                max_diff = float(np.max(np.abs(krr.predict(test) - mean)))
                u = gp_uncertainty(mean, std, test.y)
                u_lat = gp_uncertainty(mean, std_lat, test.y)
                rows.append({"material": mat_name, "n": n, "seed": seed, "selection": how,
                             "lengthscale": ls, "lam": lam, "val_log_rmse": v, "lml": lml,
                             "test_log_rmse": log_rmse(mean, test.y), **u,
                             "coverage_2sigma_latent": u_lat["coverage_2sigma"],
                             "max_abs_diff_vs_krr": max_diff})
                print(f"n={n:5d} s={seed} {how:12s} ls={ls:<6.4g} lam={lam:<8.3g} test={rows[-1]['test_log_rmse']:.4f} "
                      f"rho={u['spearman_std_abserr']:.3f} cov2sig={u['coverage_2sigma']:.3f} |GP-KRR|={max_diff:.1e}")

                if seed == cfg["seeds"][0] and n == max(sizes):
                    # (1) std vs |error| hexbin
                    err = np.abs(mean - test.y).ravel()
                    fig, ax = plt.subplots(figsize=(3.8, 3.2))
                    hb = ax.hexbin(std.ravel(), err, gridsize=50, bins="log", cmap="Blues", mincnt=1)
                    lim = [0, max(std.max(), 1e-9) * 2]
                    ax.plot(lim, lim, color="#555", lw=1, ls="--", label="|err| = σ")
                    ax.plot(lim, [2 * x for x in lim], color="#999", lw=1, ls=":", label="|err| = 2σ")
                    ax.set_xlim(0, std.max() * 1.05); ax.set_ylim(0, np.percentile(err, 99.5))
                    ax.set_xlabel("posterior std σ (log space)"); ax.set_ylabel("|error| (log space)")
                    ax.set_title(f"{mat_name} n={n} ({how}) ρ={u['spearman_std_abserr']:.2f}")
                    ax.legend(fontsize=7, frameon=False); fig.colorbar(hb, ax=ax, label="count")
                    fig.savefig(fig_dir / f"{mat_name}_n{n}_{how}_std_vs_err.png", bbox_inches="tight")
                    plt.close(fig)
                    # (2) maps on the phi_d = 90° plane: posterior std vs actual |error|
                    sd = slice_data(mat)
                    ms, ss = m.predict_with_std(sd)
                    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), constrained_layout=True)
                    for ax, z, lab in [(axes[0], ss.mean(1), "posterior std σ"),
                                       (axes[1], np.abs(ms - sd.y).mean(1), "|error|")]:
                        im = ax.pcolormesh(viz.theta_h_axis_deg(), viz.theta_d_axis_deg(), plane(z, sd).T,
                                           shading="nearest", cmap="viridis")
                        fig.colorbar(im, ax=ax, label=lab); ax.set_xlabel("θh (deg)"); ax.set_ylabel("θd (deg)")
                        ax.set_title(lab)
                    fig.suptitle(f"{mat_name}, n={n}, φd≈90° ({how}-selected)")
                    fig.savefig(fig_dir / f"{mat_name}_n{n}_{how}_maps.png", bbox_inches="tight")
                    plt.close(fig)

    df = pd.DataFrame(rows)
    out = res_dir / "gp_uncertainty.csv"
    if out.exists():
        old = pd.read_csv(out)
        df_all = pd.concat([old[old.material != mat_name], df], ignore_index=True)
    else:
        df_all = df
    df_all.to_csv(out, index=False)
    print(df.groupby(["n", "selection"])[["test_log_rmse", "spearman_std_abserr", "coverage_2sigma"]]
          .agg(["mean", "std"]).round(4))
    append_log(res_dir, f"03_gp_uncertainty {mat_name}: {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
