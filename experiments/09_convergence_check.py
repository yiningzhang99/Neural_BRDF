"""Did the large-regime MLP fits converge? Reads the validation history stored in each checkpoint.

    python experiments/09_convergence_check.py

For every large-n MLP fit (3 materials x 3 widths x {10k, 100k, all} x 2 learning rates) it reports
the best validation MSE reached within the first 50 / 75 / 90% of the steps, relative to the final
best, and whether the fit ended by early stopping (patience 20k steps) or at the 200k-step cap.
Note: the learning rate follows a cosine schedule to ~0 at 200k steps, so a flat end of the curve
is partly built in; the ratios show how much the last part of training still bought.

Output: results/tables/mlp_convergence.csv (+ a summary printed to the console).
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from brdf.common.config import load_common

PATIENCE, CAP = 20_000, 200_000


def main():
    cfg = load_common()
    ck = Path(cfg["paths"]["ckpt_dir"]) / "mlp"
    rows = []
    for p in sorted(glob.glob(str(ck / "*" / "w*" / "n*_s0_*.pt"))):
        c = torch.load(p, map_location="cpu", weights_only=False)
        h = np.array(c["history"])
        s, va = h[:, 0], h[:, 2]
        best, last = va.min(), s[-1]
        mat, width, name = Path(p).parts[-3:]
        r = {"material": mat, "width": width, "n": name.split("_")[0][1:], "file": name,
             "steps": int(last), "early_stopped": bool(c["bad"] >= PATIENCE and last < CAP)}
        for f in (0.5, 0.75, 0.9):
            r[f"val_mse_best@{int(f * 100)}% / final"] = float(va[s <= f * last].min() / best)
        rows.append(r)
    df = pd.DataFrame(rows)
    out = Path(cfg["paths"]["results_dir"]) / "tables" / "mlp_convergence.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} fits, {int(df.early_stopped.sum())} ended by early stopping, "
          f"{int((~df.early_stopped).sum())} at or near the step cap")
    for f in (50, 75, 90):
        col = f"val_mse_best@{f}% / final"
        v = df[col]
        print(f"  best val MSE after {f}% of steps / final best: median {v.median():.3f}, max {v.max():.3f} "
              f"(RMSE: max {np.sqrt(v.max()):.3f})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
