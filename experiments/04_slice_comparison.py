"""T5 / T11: slice comparison figures — ground truth vs every method, plus error maps.

    python experiments/04_slice_comparison.py --n 1024                 # all methods found in results
    python experiments/04_slice_comparison.py --n 1024 --methods ggx mlp --materials nickel

For each method it takes the row in results/runs_*.csv for (material, n, seed) with the lowest
validation error (over variants), re-fits the model with the stored constructor hyper-parameters
(`extra.init_hparams`), predicts the whole MERL grid and plots:
    slices_<material>_n<n>.png       f vs theta_h at three theta_d (log y), truth solid, models dashed
    errmap_<material>_<method>_n<n>.png   |log error| on the theta_h–theta_d plane (phi_d ≈ 90°)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from brdf.common import viz
from brdf.common.config import get_device, load_common, seed_everything
from brdf.common.dataset import Material
from brdf.common.features import from_log
from brdf.common.registry import get_model_class
from brdf.common.results import load_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="1024")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--materials", nargs="*")
    ap.add_argument("--methods", nargs="*", default=["ggx", "mlp", "krr"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_common()
    device = get_device(args.device)
    res = Path(cfg["paths"]["results_dir"])
    out_dir = res / "figures" / "slices"
    runs = load_runs(res)
    runs["n"] = runs["n"].astype(str)
    mats = args.materials or cfg["materials"]

    for mat_name in mats:
        mat = Material(mat_name, cfg)
        all_valid = mat.take(mat.valid_idx)
        grids = {"MERL (truth)": viz.to_grid(mat.table, mat.valid)}
        styles = {"MERL (truth)": {"color": "#222222", "ls": "-", "lw": 1.8}}
        for method in args.methods:
            r = runs[(runs.material == mat_name) & (runs.method == method) & (runs.n == str(args.n))
                     & (runs.seed == args.seed)]
            if r.empty:
                print(f"[skip] no {method} result for {mat_name} n={args.n} seed={args.seed}")
                continue
            r = r.sort_values("val_log_rmse").iloc[0]
            hp = json.loads(r["extra"])["init_hparams"]
            if method in ("mlp", "krr", "gp"):
                hp["device"] = device
            seed_everything(args.seed)
            model = get_model_class(method)(**hp)
            model.fit(mat.train(args.n if args.n == "all" else int(args.n), args.seed), mat.val())
            y = np.concatenate([model.predict(mat.take(c)) for c in np.array_split(all_valid.idx, 20)])
            label = f"{viz.METHOD_STYLE[method]['label']} {r['variant'] if r['variant'] != 'default' else ''}".strip()
            full = np.zeros((len(mat.table), 3)); full[all_valid.idx] = from_log(y, mat.eps)
            grids[label] = viz.to_grid(full, mat.valid)
            styles[label] = {"color": viz.METHOD_STYLE[method]["color"], "ls": "--"}
            err = np.zeros_like(full); err[all_valid.idx] = y - all_valid.y
            viz.plot_error_map(viz.to_grid(err, mat.valid), out_dir / f"errmap_{mat_name}_{method}_n{args.n}.png",
                               title=f"{mat_name}: {label}, n={args.n}", vmax=2.0)
            print(f"  {mat_name} {label}: test log_rmse (from table) {r['log_rmse']:.4f}")
        viz.plot_theta_h_curves(grids, out_dir / f"slices_{mat_name}_n{args.n}.png",
                                title=f"{mat_name}, n={args.n} (G channel)", styles=styles)
    print(f"figures -> {out_dir}")


if __name__ == "__main__":
    main()
