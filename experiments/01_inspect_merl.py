"""T1 + T2: sanity-check the MERL reader and plot ground-truth slices.

    python experiments/01_inspect_merl.py                  # all candidate materials
    python experiments/01_inspect_merl.py --materials nickel

Prints valid-point counts and value ranges, spot-checks a few angles through the official
lookup (angles -> index), and writes figures to results/figures/truth/.
"""
import argparse
from pathlib import Path

import numpy as np

from brdf.common import merl_io, viz
from brdf.common.config import load_common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--materials", nargs="*")
    args = ap.parse_args()
    cfg = load_common()
    mats = args.materials or cfg["candidate_materials"]
    fig_dir = Path(cfg["paths"]["results_dir"]) / "figures" / "truth"
    angles = merl_io.grid_angles()

    grids = {}
    for m in mats:
        path = Path(cfg["paths"]["merl_dir"]) / f"{m}.binary"
        if not path.exists():
            print(f"[missing] {path}")
            continue
        f = merl_io.read_merl(path)
        valid = merl_io.valid_mask(f, angles, cfg["min_cos"])
        neg = np.any(f < 0, axis=1).sum()
        fv = f[valid]
        print(f"\n=== {m}")
        print(f"  cells {len(f):,}  valid {valid.sum():,} ({valid.mean():.1%})  "
              f"negative-flagged {neg:,}  zero/neg-any {np.any(f <= 0, axis=1).sum():,}")
        for c, name in enumerate("RGB"):
            q = np.percentile(fv[:, c], [0, 1, 50, 99, 100])
            print(f"  {name}: min {q[0]:.3g}  p1 {q[1]:.3g}  median {q[2]:.3g}  p99 {q[3]:.3g}  max {q[4]:.3g}")
        # spot checks through the forward lookup (same as BRDFRead.cpp lookup_brdf_val)
        for th, td, pd in [(0.0, 10.0, 90.0), (5.0, 30.0, 90.0), (30.0, 30.0, 90.0), (60.0, 60.0, 45.0)]:
            val = merl_io.lookup(f, np.radians(th), np.radians(td), np.radians(pd))
            print(f"  f(th={th:>4}, td={td:>4}, pd={pd:>4} deg) = {np.array2string(val, precision=4)}")
        g = viz.to_grid(f, valid)
        grids[m] = g
        viz.plot_heatmap(g, fig_dir / f"{m}_heatmap.png", title=f"{m}  (G, φd≈90°)")
        viz.plot_theta_h_curves({m: g}, fig_dir / f"{m}_theta_h.png", title=m)

    if grids:
        viz.plot_theta_h_curves(grids, fig_dir / "all_theta_h.png", title="all candidates (G)")
        print(f"\nfigures -> {fig_dir}")


if __name__ == "__main__":
    main()
