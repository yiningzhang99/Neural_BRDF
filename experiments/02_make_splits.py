"""T3: create the fixed train/val/test split for each material (data/splits/<material>.npz).

    python experiments/02_make_splits.py            # materials in configs/common.yaml
    python experiments/02_make_splits.py --all      # all candidate materials
    python experiments/02_make_splits.py --materials chrome red-fabric2
    python experiments/02_make_splits.py --force    # overwrite (DON'T after experiments started)
"""
import argparse
import hashlib

import numpy as np

from brdf.common import merl_io
from brdf.common.config import load_common
from brdf.common.splits import load_split, make_split, save_split, split_path, train_indices


def fingerprint(sp: dict) -> str:
    """Short hash of test/val/perm_0 — must print the SAME value on laptop, Colab and cluster."""
    h = hashlib.md5()
    for k in ("test", "val", "perm_0"):
        h.update(sp[k].astype("<i4").tobytes())
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--materials", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_common()
    s = cfg["split"]
    mats = args.materials or (cfg["candidate_materials"] if args.all else cfg["materials"])
    angles = merl_io.grid_angles()

    for m in mats:
        out = split_path(cfg["paths"]["splits_dir"], m)
        if out.exists() and not args.force:
            print(f"[keep] {out}  fingerprint {fingerprint(load_split(out))}")
            continue
        f = merl_io.read_merl(f"{cfg['paths']['merl_dir']}/{m}.binary")
        valid_idx = np.flatnonzero(merl_io.valid_mask(f, angles, cfg["min_cos"]))
        split = make_split(valid_idx, s["n_test"], s["n_val"], s["seed"], s["train_seeds"])
        save_split(split, out)

        # checks: disjoint, nested
        sp = load_split(out)
        assert not (set(sp["test"]) & set(sp["val"]))
        assert not (set(sp["pool"][:100000]) & set(sp["test"]))
        a, b = train_indices(sp, 128, 0), train_indices(sp, 1024, 0)
        assert np.array_equal(a, b[:128]), "subsets must be nested"
        print(f"[made] {out}: valid {len(valid_idx):,} -> test {len(sp['test']):,}, "
              f"val {len(sp['val']):,}, pool {len(sp['pool']):,}  fingerprint {fingerprint(sp)}")


if __name__ == "__main__":
    main()
