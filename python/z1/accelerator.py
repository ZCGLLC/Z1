"""Z1 accelerator front-end.

    import z1
    z = z1.Accelerator()
    C = z.matmul(A, B)
    C = z.relu(C)
"""

from __future__ import annotations

import os
from typing import Literal

import numpy as np

from .functional import FunctionalBackend
from .metrics import Metrics
from .params import MAX_DIM


BackendName = Literal["auto", "rtl", "functional"]


def _select_backend(kind: BackendName):
    if kind == "functional":
        return FunctionalBackend(), "functional"
    if kind == "rtl":
        from .rtl_backend import RTLBackend

        return RTLBackend(), "rtl"
    # auto
    if os.environ.get("Z1_BACKEND") == "functional":
        return FunctionalBackend(), "functional"
    try:
        from .rtl_backend import RTLBackend

        return RTLBackend(), "rtl"
    except (OSError, FileNotFoundError, RuntimeError):
        return FunctionalBackend(), "functional"


class Accelerator:
    """Host runtime for the Z1 INT8 accelerator."""

    def __init__(self, backend: BackendName = "auto") -> None:
        self._dev, self.backend_name = _select_backend(backend)
        self.last_metrics = Metrics()

    def reset(self) -> None:
        self._dev.reset()
        self.last_metrics = Metrics()

    def matmul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """INT8 GEMM: C[m,n] = sum_k A[m,k] * B[k,n]  (INT32 accumulators)."""
        A = np.asarray(A, dtype=np.int8)
        B = np.asarray(B, dtype=np.int8)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        if B.ndim == 1:
            B = B.reshape(-1, 1)
        if A.ndim != 2 or B.ndim != 2:
            raise ValueError("matmul expects 2-D operands")
        m, k = A.shape
        k2, n = B.shape
        if k != k2:
            raise ValueError(f"inner dimensions do not match: {A.shape} @ {B.shape}")
        if max(m, n, k) > MAX_DIM:
            return self._tiled_matmul(A, B)
        self._dev.load_a(A)
        self._dev.load_b(B)
        C = self._dev.matmul(m, n, k)
        self.last_metrics = self._dev.last_metrics
        return C

    def relu(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.int32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        m, n = X.shape
        if m > MAX_DIM or n > MAX_DIM:
            raise ValueError(f"ReLU shape {X.shape} exceeds {MAX_DIM}")
        self._dev.load_c(X)
        Y = self._dev.relu(m, n)
        self.last_metrics = self._dev.last_metrics
        return Y

    def _tiled_matmul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Host-side tiling for matrices larger than on-chip SRAM."""
        m, k = A.shape
        _, n = B.shape
        C = np.zeros((m, n), dtype=np.int32)
        total = Metrics(op="matmul", m=m, n=n, k=k)
        for i0 in range(0, m, MAX_DIM):
            for j0 in range(0, n, MAX_DIM):
                for k0 in range(0, k, MAX_DIM):
                    At = A[i0 : i0 + MAX_DIM, k0 : k0 + MAX_DIM]
                    Bt = B[k0 : k0 + MAX_DIM, j0 : j0 + MAX_DIM]
                    self._dev.load_a(At)
                    self._dev.load_b(Bt)
                    Ct = self._dev.matmul(At.shape[0], Bt.shape[1], At.shape[1])
                    C[i0 : i0 + At.shape[0], j0 : j0 + Bt.shape[1]] += Ct
                    met = self._dev.last_metrics
                    total.cycles += met.cycles
                    total.macs += met.macs
                    total.mem_reads += met.mem_reads
                    total.mem_writes += met.mem_writes
                    total.compute_cycles += met.compute_cycles
        self.last_metrics = total
        return C
