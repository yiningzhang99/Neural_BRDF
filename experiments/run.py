"""Generic experiment runner: every method, every material, every (n, seed), one code path.

    python experiments/run.py --config configs/learned/mlp_small.yaml
    python experiments/run.py --config configs/analytic/ggx.yaml --materials nickel
    python experiments/run.py --config configs/learned/mlp_large.yaml --shard 3 --num-shards 8   # cluster
    python experiments/run.py --config configs/learned/nystrom.yaml --only n_centers=57,188      # sweep subset

Config keys (see configs/*):
    method   : ggx | ggx2 | mlp | krr | gp | nystrom | ggx_mlp | ggx_krr
    sizes    : list of n (ints or "all")
    seeds    : training-subset seeds
    sweep    : {param: [values]}  every combination is REPORTED as its own row (e.g. MLP width)
    grid     : {param: [values]}  every combination is TRIED, best on VALIDATION log-RMSE is kept
    fixed    : {param: value}     passed to every model
    variant  : format string naming a sweep point, e.g. "w{width}"
    checkpoint: true -> pass a per-run checkpoint path (MLP resumes after interruption)

Finished (material, method, variant, n, seed) rows already in results/runs_*.csv are skipped,
so rerunning after a crash only does the missing work.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

from brdf.common.config import get_device, load_experiment, seed_everything
from brdf.common.dataset import Material
from brdf.common.metrics import accuracy, gp_uncertainty, log_rmse, measure
from brdf.common.registry import get_model_class
from brdf.common.results import ResultsWriter, append_log, done_keys, run_key


def product(d: dict | None) -> list[dict]:
    if not d:
        return [{}]
    keys = list(d)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(d[k] for k in keys))]


def build_jobs(cfg: dict, materials: list[str]) -> list[tuple]:
    jobs = []
    for m in materials:
        for n in cfg["sizes"]:
            for seed in cfg.get("seeds", [0]):
                for sw in product(cfg.get("sweep")):
                    jobs.append((m, n, seed, sw))
    return jobs


def short_hash(d: dict) -> str:
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--materials", nargs="*")
    ap.add_argument("--sizes", nargs="*", help="override sizes, e.g. 128 1024 all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", nargs="*", default=[], metavar="KEY=V1,V2",
                    help="run only these sweep values, e.g. width=16 or n_centers=57,188")
    ap.add_argument("--dry-run", action="store_true", help="list jobs and exit")
    args = ap.parse_args()

    cfg = load_experiment(args.config)
    method = cfg["method"]
    if args.sizes:
        cfg["sizes"] = [s if s == "all" else int(s) for s in args.sizes]
    materials = args.materials or cfg.get("materials")
    for spec in args.only:
        key, vals = spec.split("=", 1)
        keep = vals.split(",")
        cfg["sweep"][key] = [v for v in cfg["sweep"][key] if str(v) in keep]
    device = get_device(args.device or cfg.get("fixed", {}).get("device", "auto"))
    if method in ("ggx", "ggx2"):
        device = "cpu"          # scipy least squares; memory is measured with tracemalloc
    Model = get_model_class(method)
    paths = cfg["paths"]

    jobs = build_jobs(cfg, materials)
    jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    variant_fmt = cfg.get("variant", "default")
    done = done_keys(paths["results_dir"])
    todo = [j for j in jobs if run_key(j[0], method, variant_fmt.format(**j[3]), j[1], j[2]) not in done]
    print(f"[{method}] {len(jobs)} jobs in shard {args.shard}/{args.num_shards}, "
          f"{len(jobs) - len(todo)} already done, {len(todo)} to run, device={device}")
    if args.dry_run:
        for j in todo:
            print("  ", j)
        return

    tag = f"{socket.gethostname()}_{method}_s{args.shard}"
    writer = ResultsWriter(paths["results_dir"], tag=tag)
    cache: dict[str, Material] = {}

    for (mat_name, n, seed, sw) in todo:
        variant = variant_fmt.format(**sw)
        if mat_name not in cache:
            cache.clear()
            cache[mat_name] = Material(mat_name, cfg)
        mat = cache[mat_name]
        train, val, test = mat.train(n, seed), mat.val(), mat.test()

        best = None
        search_t0 = time.perf_counter()
        grid = product(cfg.get("grid"))
        for g in grid:
            hp = {**cfg.get("fixed", {}), **sw, **g, "seed": seed}
            if method not in ("ggx", "ggx2"):
                hp["device"] = device
            if cfg.get("checkpoint"):
                hp["ckpt_path"] = str(Path(paths["ckpt_dir"]) / method / mat_name / variant
                                      / f"n{n}_s{seed}_{short_hash(g)}.pt")
            seed_everything(seed)
            model = Model(**hp)
            try:
                with measure(device) as cost:
                    info = model.fit(train, val)
            except np.linalg.LinAlgError as e:
                print(f"   skip {g}: {e}")
                continue
            v = log_rmse(model.predict(val), val.y)
            print(f"   {mat_name} n={n} s={seed} {variant} {g} -> val {v:.4f} ({cost.train_time_s:.1f}s)")
            if best is None or v < best[0]:
                best = (v, model, g, info, cost, hp)
        if best is None:
            print(f"!! all grid points failed for {mat_name} n={n} s={seed}")
            continue

        v, model, g, info, cost, hp = best
        y_pred = model.predict(test)
        acc = accuracy(y_pred, test)
        extra = {"fit_info": info, "grid_size": len(grid),
                 "search_time_s": time.perf_counter() - search_t0, "chosen": g,
                 "init_hparams": {k: x for k, x in hp.items() if k not in ("device", "ckpt_path")}}
        if hasattr(model, "predict_with_std"):
            mean, std = model.predict_with_std(test)
            extra["gp"] = gp_uncertainty(mean, std, test.y)
            extra["storage_bytes_with_var"] = model.storage_bytes_with_variance()
        row = {"material": mat_name, "method": method, "variant": variant, "n": n, "seed": seed,
               **acc, "val_log_rmse": v, "storage_bytes": model.storage_bytes(),
               "n_params": model.n_params(), "train_time_s": cost.train_time_s,
               "peak_mem_mb": cost.peak_mem_mb, "device": device,
               "hparams": model.describe(), "extra": extra, "config": cfg["_config_path"]}
        writer.append(row)
        print(f"== {mat_name} {method}/{variant} n={n} s={seed}: test log_rmse={acc['log_rmse']:.4f} "
              f"lin_rmse={acc['linear_rmse']:.4g} storage={model.storage_bytes()}B")

    append_log(paths["results_dir"], f"run.py {args.config} shard {args.shard}: {len(todo)} runs done")


if __name__ == "__main__":
    sys.exit(main())
