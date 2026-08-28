"""Cycle-accurate functional model of the Z1 v0.1 accelerator.

Used as a fast backend and as a reference for the RTL. GEMM results are
computed with NumPy; cycle/memory counters follow the controller FSM.
"""

from __future__ import annotations

import numpy as np

from .metrics import Metrics, predicted_matmul_metrics
from .params import ARRAY, MAX_DIM, STRIDE


class FunctionalBackend:
    def __init__(self) -> None:
        self.mem_a = np.zeros((MAX_DIM, STRIDE), dtype=np.int8)
        self.mem_b = np.zeros((MAX_DIM, STRIDE), dtype=np.int8)  # indexed [n, k]
        self.mem_c = np.zeros((MAX_DIM, STRIDE), dtype=np.int32)
        self.last_metrics = Metrics()
        self.m = 0
        self.n = 0
        self.k = 0

    def reset(self) -> None:
        self.mem_a.fill(0)
        self.mem_b.fill(0)
        self.mem_c.fill(0)
        self.last_metrics = Metrics()

    def load_a(self, A: np.ndarray) -> None:
        A = np.asarray(A, dtype=np.int8)
        if A.ndim != 2:
            raise ValueError("A must be 2-D")
        m, k = A.shape
        self._check_dims(m, k)
        self.mem_a[:m, :k] = A

    def load_b(self, B: np.ndarray) -> None:
        B = np.asarray(B, dtype=np.int8)
        if B.ndim != 2:
            raise ValueError("B must be 2-D")
        k, n = B.shape
        self._check_dims(n, k)
        # Hardware layout: mem_b[n, k] = B[k, n]
        self.mem_b[:n, :k] = B.T

    def load_c(self, C: np.ndarray) -> None:
        C = np.asarray(C, dtype=np.int32)
        if C.ndim != 2:
            raise ValueError("C must be 2-D")
        m, n = C.shape
        self._check_dims(m, n)
        self.mem_c[:m, :n] = C

    def store_c(self, m: int, n: int) -> np.ndarray:
        return self.mem_c[:m, :n].copy()

    def matmul(self, m: int, n: int, k: int) -> np.ndarray:
        self._check_dims(m, n, k)
        A = self.mem_a[:m, :k].astype(np.int32)
        B = self.mem_b[:n, :k].T.astype(np.int32)  # back to [k, n]
        C = A @ B
        self.mem_c[:m, :n] = C.astype(np.int32)
        self.last_metrics = predicted_matmul_metrics(m, n, k)
        self.m, self.n, self.k = m, n, k
        return self.store_c(m, n)

    def relu(self, m: int, n: int) -> np.ndarray:
        self._check_dims(m, n)
        n_tiles = (n + ARRAY - 1) // ARRAY
        self.mem_c[:m, :n] = np.maximum(self.mem_c[:m, :n], 0)
        # PREP + DONE + M * n_tiles RMW cycles
        cycles = 2 + m * n_tiles
        writes = m * n
        self.last_metrics = Metrics(
            cycles=cycles,
            macs=0,
            mem_reads=writes,
            mem_writes=writes,
            compute_cycles=0,
            m=m,
            n=n,
            k=0,
            op="relu",
        )
        return self.store_c(m, n)

    def clear(self, m: int, n: int) -> None:
        self.mem_c[:m, :n] = 0
        n_tiles = (n + ARRAY - 1) // ARRAY
        self.last_metrics = Metrics(
            cycles=2 + m * n_tiles,
            m=m,
            n=n,
            op="clear",
            mem_writes=m * n,
        )

    @staticmethod
    def _check_dims(*dims: int) -> None:
        for d in dims:
            if d < 0 or d > MAX_DIM:
                raise ValueError(f"dimension {d} outside 0..{MAX_DIM}")
