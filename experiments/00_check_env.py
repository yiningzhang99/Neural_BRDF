"""Check the environment before running anything (local / Colab / cluster).

    python experiments/00_check_env.py
"""
import platform
from pathlib import Path

import numpy as np
import scipy
import torch

from brdf.common.config import load_common
from brdf.common.splits import split_path


def main():
    cfg = load_common()
    print(f"python {platform.python_version()}  numpy {np.__version__}  scipy {scipy.__version__}  torch {torch.__version__}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  cuda:{i} {p.name}  {p.total_memory / 2**30:.1f} GB")
    else:
        print("  CUDA not available -> MLP/KRR run on CPU")
    print(f"paths: {cfg['paths']}")
    for m in cfg["candidate_materials"]:
        b = Path(cfg["paths"]["merl_dir"]) / f"{m}.binary"
        s = split_path(cfg["paths"]["splits_dir"], m)
        mark = "*" if m in cfg["materials"] else " "
        print(f" {mark} {m:22s} data {'ok' if b.exists() else 'MISSING'}   split {'ok' if s.exists() else 'missing'}")
    print("(* = in configs/common.yaml `materials`)")


if __name__ == "__main__":
    main()
