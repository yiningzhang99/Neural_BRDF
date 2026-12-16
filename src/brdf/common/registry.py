"""Method name (as used in configs / results) -> model class. Imports are lazy so that
analytic-only runs never import torch-heavy modules and vice versa."""
from __future__ import annotations

import importlib

_REGISTRY = {
    "ggx": ("brdf.analytic.fit", "GGXModel"),
    "ggx2": ("brdf.analytic.fit", "GGX2Model"),
    "mlp": ("brdf.learned.neural.mlp", "MLPModel"),
    "krr": ("brdf.learned.kernel.krr", "KRRModel"),
    "gp": ("brdf.learned.kernel.gp", "GPModel"),
    "nystrom": ("brdf.learned.kernel.nystrom", "NystromKRRModel"),
    "ggx_mlp": ("brdf.learned.hybrid", "GGXMLPModel"),
    "ggx_krr": ("brdf.learned.hybrid", "GGXKRRModel"),
}

FAMILY = {"ggx": "analytic", "ggx2": "analytic", "mlp": "learned/neural", "krr": "learned/kernel",
          "gp": "learned/kernel", "nystrom": "learned/kernel", "ggx_mlp": "hybrid", "ggx_krr": "hybrid"}


def get_model_class(method: str):
    if method not in _REGISTRY:
        raise KeyError(f"unknown method '{method}', choose from {sorted(_REGISTRY)}")
    mod, cls = _REGISTRY[method]
    return getattr(importlib.import_module(mod), cls)


def methods() -> list[str]:
    return sorted(_REGISTRY)
