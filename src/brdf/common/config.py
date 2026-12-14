"""Config loading, path resolution and seeding.

All paths in configs/common.yaml are relative to the repo root unless absolute.
Environment variables override them so the same code runs locally, on Colab
(e.g. data on Google Drive) and on the cluster (e.g. data on scratch):

    BRDF_DATA_ROOT    -> paths.data_root (merl_dir / splits_dir follow it)
    BRDF_RESULTS_DIR  -> paths.results_dir
    BRDF_CKPT_DIR     -> paths.ckpt_dir
"""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_common() -> dict:
    cfg = load_yaml(CONFIG_DIR / "common.yaml")
    p = cfg["paths"]
    if os.environ.get("BRDF_DATA_ROOT"):
        root = Path(os.environ["BRDF_DATA_ROOT"])
        p["data_root"] = str(root)
        p["merl_dir"] = str(root / "merl")
        p["splits_dir"] = str(root / "splits")
    if os.environ.get("BRDF_RESULTS_DIR"):
        p["results_dir"] = os.environ["BRDF_RESULTS_DIR"]
    if os.environ.get("BRDF_CKPT_DIR"):
        p["ckpt_dir"] = os.environ["BRDF_CKPT_DIR"]
    for k in list(p):
        p[k] = str(_resolve(p[k]))
    return cfg


def load_experiment(path: str | Path) -> dict:
    """Experiment config merged on top of common.yaml (experiment keys win)."""
    common = load_common()
    exp = load_yaml(path)
    merged = copy.deepcopy(common)
    merged.update(exp)
    merged["_config_path"] = str(path)
    return merged


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(pref: str | None = None) -> str:
    """'auto' / None -> cuda if available else cpu."""
    import torch

    if pref in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref
