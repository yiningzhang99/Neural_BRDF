"""Results table: one long CSV, one row per (material, method, variant, n, seed) run.

Each process appends to its OWN file results/runs_<tag>.csv (tag = host + shard), so 8 GPU
jobs on the cluster never write the same file. load_runs() concatenates them all.
"""
from __future__ import annotations

import csv
import json
import socket
import time
from pathlib import Path

import pandas as pd

COLUMNS = [
    "material", "method", "variant", "n", "seed",
    "log_rmse", "linear_rmse", "val_log_rmse", "storage_bytes", "n_params",
    "train_time_s", "peak_mem_mb", "device", "hparams", "extra", "config", "timestamp",
]


def run_key(material, method, variant, n, seed) -> tuple:
    return (str(material), str(method), str(variant), str(n), str(seed))


class ResultsWriter:
    def __init__(self, results_dir: str | Path, tag: str | None = None):
        self.dir = Path(results_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        tag = tag or socket.gethostname()
        self.path = self.dir / f"runs_{tag}.csv"

    def append(self, row: dict) -> None:
        row = dict(row)
        for k in ("hparams", "extra"):
            if isinstance(row.get(k), dict):
                row[k] = json.dumps(row[k], sort_keys=True, default=float)
        row.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
        new = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def load_runs(results_dir: str | Path) -> pd.DataFrame:
    files = sorted(Path(results_dir).glob("runs_*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # n is "128" in a file that also holds "all" but 128 in an all-numeric file: normalize types
    # before comparing, or duplicates across files are missed
    df["n"] = df["n"].astype(str)
    df["seed"] = df["seed"].astype(int)
    df["variant"] = df["variant"].astype(str)
    # the same run may exist twice (e.g. laptop + cluster both ran it): keep the earliest
    key = ["material", "method", "variant", "n", "seed"]
    df = df.sort_values("timestamp").drop_duplicates(subset=key, keep="first")
    return df.reset_index(drop=True)


def done_keys(results_dir: str | Path) -> set:
    df = load_runs(results_dir)
    return {run_key(*r) for r in df[["material", "method", "variant", "n", "seed"]].astype(str).values}


def append_log(results_dir: str | Path, line: str) -> None:
    """Human-readable progress log (tasks.md: one line per finished task)."""
    p = Path(results_dir) / "log.md"
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {line}\n")
