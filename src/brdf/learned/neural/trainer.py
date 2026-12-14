"""Generic training loop: Adam + cosine LR, early stopping on validation, resumable checkpoints.

Whole dataset lives on the GPU; minibatches are random index slices (fast for tiny networks,
where launching kernels, not FLOPs, is the bottleneck).

Checkpointing: if TrainConfig.ckpt_path is set, the full state (weights, optimizer, scheduler,
epoch, best weights, early-stopping counter, RNG) is written at most every `ckpt_every_s` seconds
of wall time, and at the end / on early stop (atomically: write tmp then rename). Time-based, not
per-epoch: with n = 10k an epoch is only 2 steps, and per-epoch saves to a network drive (Colab +
Google Drive) would dominate the run time. Re-running the same job resumes from the checkpoint.
"""
from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


@dataclass
class TrainConfig:
    lr: float = 3e-3
    weight_decay: float = 0.0
    batch_size: int = 8192
    max_epochs: int = 2000
    max_steps: int = 20000       # hard cap on optimizer steps (whichever comes first)
    eval_every_steps: int = 100  # validate (at an epoch boundary) once this many steps passed
    patience_steps: int = 5000   # stop when val has not improved for this many steps
    ckpt_path: str | None = None
    ckpt_every_s: float = 60.0   # checkpoint at most this often (seconds)
    min_delta: float = 1e-6


def _save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(net: nn.Module, x: torch.Tensor, y: torch.Tensor, val: tuple | None,
          cfg: TrainConfig) -> dict:
    n = len(x)
    bs = min(cfg.batch_size, n)
    steps_per_epoch = math.ceil(n / bs)
    max_epochs = min(cfg.max_epochs, math.ceil(cfg.max_steps / steps_per_epoch))
    total_steps = max_epochs * steps_per_epoch

    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    loss_fn = nn.MSELoss()

    start_epoch, best_val, best_state, bad, last_eval = 0, math.inf, None, 0, 0
    history = []
    ckpt = Path(cfg.ckpt_path) if cfg.ckpt_path else None
    if ckpt is not None and ckpt.exists():
        # load on CPU: RNG states must stay CPU ByteTensors; load_state_dict moves weights and
        # optimizer state to the model's device itself
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start_epoch, best_val, best_state, bad = s["epoch"], s["best_val"], s["best_state"], s["bad"]
        last_eval = s.get("last_eval", start_epoch * steps_per_epoch)
        history = s.get("history", [])
        torch.set_rng_state(s["rng_cpu"])
        if s.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(s["rng_cuda"])
        print(f"  resumed from {ckpt} at epoch {start_epoch}")

    def evaluate():
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(val[0]), val[1]).item()
        net.train()
        return v

    epochs_done = start_epoch
    stopped_early = False
    tot = torch.zeros((), device=x.device)   # accumulate on device: sync only at evaluation
    seen = 0
    last_ckpt = time.monotonic()
    net.train()
    for epoch in range(start_epoch, max_epochs):
        epochs_done = epoch + 1
        perm = torch.randperm(n, device=x.device)
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[idx]), y[idx])
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(idx)
            seen += len(idx)

        step = (epoch + 1) * steps_per_epoch
        if val is not None and (step - last_eval >= cfg.eval_every_steps or epoch + 1 == max_epochs):
            train_loss = (tot / max(seen, 1)).item()      # mean train loss since last eval (one sync)
            tot.zero_(); seen = 0
            v = evaluate()
            history.append((step, train_loss, v))
            if v < best_val - cfg.min_delta:
                best_val, bad = v, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                bad += step - last_eval
            last_eval = step
            if bad >= cfg.patience_steps:
                stopped_early = True

        if ckpt is not None and (time.monotonic() - last_ckpt >= cfg.ckpt_every_s or stopped_early
                                 or epoch + 1 == max_epochs):
            last_ckpt = time.monotonic()
            _save(ckpt, {"net": net.state_dict(), "opt": opt.state_dict(),
                         "sched": sched.state_dict(), "epoch": epoch + 1, "best_val": best_val,
                         "best_state": best_state, "bad": bad, "last_eval": last_eval, "history": history,
                         "rng_cpu": torch.get_rng_state(),
                         "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None})
        if stopped_early:
            break

    if best_state is not None:
        net.load_state_dict(best_state)
    return {"epochs": epochs_done, "steps": epochs_done * steps_per_epoch,
            "best_val_mse_std": best_val, "stopped_early": stopped_early,
            "final_train_mse_std": history[-1][1] if history else None}
