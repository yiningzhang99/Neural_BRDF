"""The interface every BRDF model implements (analytic and learned alike).

Contract (fair comparison):
  * fit() sees only the training set (and the validation set if it does early stopping);
  * predict() returns log(eps + f), shape (N, 3) — the SAME space for every model;
  * storage_bytes() counts what must be stored to evaluate the model, at float32.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .dataset import BRDFData

BYTES_F32 = 4


class BRDFModel(ABC):
    name: str = "base"

    def __init__(self, **hparams):
        self.hparams = hparams

    @abstractmethod
    def fit(self, train: BRDFData, val: BRDFData | None = None) -> dict:
        """Train. Returns a dict of extra info to log (e.g. n_iter); may be empty."""

    @abstractmethod
    def predict(self, data: BRDFData) -> np.ndarray:
        """(N, 3) predictions in log space."""

    @abstractmethod
    def storage_bytes(self) -> int:
        """Bytes needed to store the fitted model (float32 everywhere)."""

    def n_params(self) -> int:
        return self.storage_bytes() // BYTES_F32

    def describe(self) -> dict:
        """Hyper-parameters (and fitted scalars worth logging) for the results table."""
        return dict(self.hparams)
