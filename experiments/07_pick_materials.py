"""Pick the extra materials for the cross-material check, by a fixed rule decided before any
results were seen:

    the 3 remaining candidates from configs/common.yaml (chosen at the start of the project from
    the MERL previews) + 6 drawn uniformly at random (numpy default_rng(2026)) from the other
    94 materials of the archive (configs/merl_materials.txt, sorted).

    python experiments/07_pick_materials.py        # prints the 9 names
"""
from pathlib import Path

import numpy as np

from brdf.common.config import load_common

SEED = 2026
N_RANDOM = 6


def pick():
    cfg = load_common()
    root = Path(__file__).resolve().parents[1]
    names = sorted(l.strip() for l in (root / "configs" / "merl_materials.txt").read_text().splitlines() if l.strip())
    main = set(cfg["materials"])
    cands = [m for m in cfg["candidate_materials"] if m not in main]
    rest = [m for m in names if m not in main and m not in cands]
    rng = np.random.default_rng(SEED)
    drawn = sorted(rng.choice(rest, size=N_RANDOM, replace=False).tolist())
    return cands, drawn


if __name__ == "__main__":
    cands, drawn = pick()
    print("candidates:", " ".join(cands))
    print("random    :", " ".join(drawn))
    print(" ".join(cands + drawn))
