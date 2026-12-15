"""Sensitivity analysis: how much do grazing-angle points drive the comparison?

The MAIN experiments keep every geometrically valid cell. Here we additionally drop "grazing"
cells, min(cos θi, cos θo) <= THR, WITHOUT touching the main splits or results:

  mode A  "main_model": the main-experiment model (same hyper-parameters, refit deterministically
          on the same training set) evaluated on the non-grazing part of the main test set.
  mode B  "refit":      training, validation and test all restricted to non-grazing cells
          (filtered prefixes of the same nested permutation), hyper-parameters re-selected on
          the filtered validation set.

    python experiments/05_grazing_sensitivity.py                         # GGX + KRR, CPU
    python experiments/05_grazing_sensitivity.py --methods mlp --sizes 1024 --variants w64 --device cuda

Output: results/sensitivity/grazing_<method>.csv  (one row per material x method x variant x n x seed
x threshold x mode) and a summary figure results/sensitivity/grazing_n<n>.png.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brdf.common import merl_io
from brdf.common.config import get_device, load_common, load_experiment, seed_everything
from brdf.common.dataset import Material
from brdf.common.metrics import linear_rmse, log_rmse
from brdf.common.registry import get_model_class
from brdf.common.results import load_runs

GRID_CONFIG = {"ggx": None, "krr": "configs/learned/krr_small.yaml", "mlp": "configs/learned/mlp_small.yaml"}


def min_cos_all(mat: Material) -> np.ndarray:
    wi, wo = merl_io.half_diff_to_in_out(mat.angles)
    return np.minimum(wi[:, 2], wo[:, 2])


def filtered_train(mat: Material, ok: np.ndarray, n: int, seed: int) -> np.ndarray:
    """First n non-grazing points of the SAME nested permutation used by the main experiments."""
    order = mat.split["pool"][mat.split[f"perm_{seed}"]]
    return order[ok[order]][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["ggx", "krr"])
    ap.add_argument("--materials", nargs="*")
    ap.add_argument("--sizes", nargs="*", type=int, default=[128, 256, 512, 1024])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--thresholds", nargs="*", type=float, default=[0.1, 0.25])
    ap.add_argument("--variants", nargs="*", help="only these variants, e.g. w64 (default: all)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cfg = load_common()
    device = get_device(args.device)
    out_dir = Path(cfg["paths"]["results_dir"]) / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(cfg["paths"]["results_dir"])
    runs["n"] = runs["n"].astype(str)
    mats = args.materials or cfg["materials"]

    for method in args.methods:
        Model = get_model_class(method)
        gcfg = load_experiment(GRID_CONFIG[method]) if GRID_CONFIG[method] else None
        grid = [dict(zip(gcfg["grid"], v)) for v in itertools.product(*gcfg["grid"].values())] if gcfg else [{}]
        rows = []
        for mat_name in mats:
            mat = Material(mat_name, cfg)
            mc = min_cos_all(mat)
            test_full, val_full = mat.test(), mat.val()
            for n, seed in itertools.product(args.sizes, args.seeds):
                main_rows = runs[(runs.material == mat_name) & (runs.method == method)
                                 & (runs.n == str(n)) & (runs.seed == seed)]
                if args.variants:
                    main_rows = main_rows[main_rows.variant.isin(args.variants)]
                if main_rows.empty:
                    print(f"[skip] no main {method} run for {mat_name} n={n} s={seed}")
                    continue
                for _, r in main_rows.iterrows():
                    hp = json.loads(r["extra"])["init_hparams"]
                    if method != "ggx":
                        hp["device"] = device
                    # ---- mode A: main model, refit deterministically, filtered test
                    seed_everything(seed)
                    m = Model(**hp); m.fit(mat.train(n, seed), val_full)
                    y_full = m.predict(test_full)
                    for thr in args.thresholds:
                        keep = mc[test_full.idx] > thr
                        rows.append({"material": mat_name, "method": method, "variant": r["variant"], "n": n,
                                     "seed": seed, "threshold": thr, "mode": "main_model",
                                     "test_frac_kept": float(keep.mean()),
                                     "log_rmse_full": log_rmse(y_full, test_full.y),
                                     "log_rmse_main_table": r["log_rmse"],
                                     "log_rmse": log_rmse(y_full[keep], test_full.y[keep]),
                                     "linear_rmse": linear_rmse(y_full[keep], test_full.f[keep], mat.eps),
                                     "hparams": json.dumps({k: v for k, v in hp.items() if k != "device"})})
                    # ---- mode B: everything restricted to non-grazing cells
                    for thr in args.thresholds:
                        ok = mc > thr
                        tr = mat.take(filtered_train(mat, ok, n, seed))
                        va = mat.take(val_full.idx[ok[val_full.idx]])
                        te = mat.take(test_full.idx[ok[test_full.idx]])
                        sweep = {k: hp[k] for k in ("width",) if k in hp}       # keep MLP width fixed
                        best = None
                        for g in grid:
                            hp_b = {**hp, **g, **sweep}
                            hp_b.pop("ckpt_path", None)
                            seed_everything(seed)
                            mb = Model(**hp_b)
                            try:
                                mb.fit(tr, va)
                            except np.linalg.LinAlgError:
                                continue
                            v = log_rmse(mb.predict(va), va.y)
                            if best is None or v < best[0]:
                                best = (v, mb, g)
                        v, mb, g = best
                        yb = mb.predict(te)
                        rows.append({"material": mat_name, "method": method, "variant": r["variant"], "n": n,
                                     "seed": seed, "threshold": thr, "mode": "refit",
                                     "test_frac_kept": len(te) / len(test_full),
                                     "log_rmse": log_rmse(yb, te.y),
                                     "linear_rmse": linear_rmse(yb, te.f, mat.eps),
                                     "val_log_rmse": v, "hparams": json.dumps({**{k: x for k, x in hp.items()
                                                                                if k != "device"}, **g})})
                    a = [x for x in rows if x["mode"] == "main_model"][-1]
                    print(f"{mat_name:20s} {method}/{r['variant']:7s} n={n:4d} s={seed} "
                          f"full {a['log_rmse_full']:.4f} (table {a['log_rmse_main_table']:.4f})  "
                          f"thr{args.thresholds[-1]}: main_model {a['log_rmse']:.4f} refit {rows[-1]['log_rmse']:.4f}")
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"grazing_{method}.csv", index=False)
        print(f"-> {out_dir / f'grazing_{method}.csv'}")


if __name__ == "__main__":
    main()
