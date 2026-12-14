"""MLPModel: small fully-connected ReLU network, features (4) -> log(eps+f) (3).

Architecture (in the spirit of Sztrajman et al. 2021, adapted to our shared 4-d encoding):
    Linear(4, w) - ReLU - [Linear(w, w) - ReLU] x (depth-1) - Linear(w, 3)
Targets are standardized per channel with the training mean / std (6 extra stored floats);
the loss is plain MSE on standardized log values, i.e. proportional to the shared log-space
objective.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ...common.base import BRDFModel, BYTES_F32
from ...common.config import get_device
from ...common.dataset import BRDFData
from ...common.features import N_FEATURES
from .trainer import TrainConfig, train


def build_mlp(width: int, depth: int, n_in: int = N_FEATURES, n_out: int = 3) -> nn.Sequential:
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class MLPModel(BRDFModel):
    name = "mlp"

    def __init__(self, width: int = 32, depth: int = 2, lr: float = 3e-3, weight_decay: float = 0.0,
                 batch_size: int = 8192, max_epochs: int = 2000, max_steps: int = 20000,
                 eval_every_steps: int = 100, patience_steps: int = 5000, device: str = "auto",
                 ckpt_path: str | None = None, ckpt_every_s: float = 60.0, seed: int = 0, **kw):
        super().__init__(width=width, depth=depth, lr=lr, weight_decay=weight_decay,
                         batch_size=batch_size, max_epochs=max_epochs, max_steps=max_steps,
                         eval_every_steps=eval_every_steps, patience_steps=patience_steps, **kw)
        self.device = get_device(device)
        self.seed = seed
        self.tc = TrainConfig(lr=lr, weight_decay=weight_decay, batch_size=batch_size,
                              max_epochs=max_epochs, max_steps=max_steps,
                              eval_every_steps=eval_every_steps, patience_steps=patience_steps,
                              ckpt_path=ckpt_path, ckpt_every_s=ckpt_every_s)
        self.net = None
        self.y_mean = self.y_std = None

    def _x(self, data: BRDFData) -> torch.Tensor:
        return torch.as_tensor(data.features, dtype=torch.float32, device=self.device)

    def fit(self, train_data: BRDFData, val: BRDFData | None = None) -> dict:
        torch.manual_seed(self.seed)
        self.y_mean = train_data.y.mean(0)
        self.y_std = train_data.y.std(0) + 1e-8
        norm = lambda d: torch.as_tensor((d.y - self.y_mean) / self.y_std, dtype=torch.float32,
                                         device=self.device)
        self.net = build_mlp(self.hparams["width"], self.hparams["depth"]).to(self.device)
        val_xy = (self._x(val), norm(val)) if val is not None else None
        info = train(self.net, self._x(train_data), norm(train_data), val_xy, self.tc)
        return info

    @torch.no_grad()
    def predict(self, data: BRDFData, batch: int = 262144) -> np.ndarray:
        self.net.eval()
        x = self._x(data)
        out = torch.cat([self.net(x[i:i + batch]) for i in range(0, len(x), batch)])
        return out.double().cpu().numpy() * self.y_std + self.y_mean

    def storage_bytes(self) -> int:
        n = sum(p.numel() for p in self.net.parameters())
        return (n + 6) * BYTES_F32          # + per-channel target mean / std
