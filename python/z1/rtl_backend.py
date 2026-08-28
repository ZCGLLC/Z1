"""Verilator-backed Z1 device via libz1sim.so."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from .metrics import Metrics
from .params import (
    A_BASE,
    B_BASE,
    C_BASE,
    MAX_DIM,
    OP_CLEAR,
    OP_MATMUL,
    OP_RELU,
    REG_COMP_CYC,
    REG_CTRL,
    REG_CYCLES,
    REG_DIM_K,
    REG_DIM_M,
    REG_DIM_N,
    REG_MACS,
    REG_MEM_RD,
    REG_MEM_WR,
    STRIDE,
)


def _find_library() -> Path:
    env = os.environ.get("Z1_LIB")
    if env:
        p = Path(env)
        if p.exists():
            return p
    here = Path(__file__).resolve()
    repo = here.parents[2]
    candidates = [
        repo / "build" / "libz1sim.so",
        repo / "python" / "z1" / "libz1sim.so",
        Path.cwd() / "build" / "libz1sim.so",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "libz1sim.so not found. Run `make lib` from the repository root."
    )


class RTLBackend:
    def __init__(self, lib_path: str | os.PathLike | None = None) -> None:
        path = Path(lib_path) if lib_path else _find_library()
        self._lib = ctypes.CDLL(str(path))
        self._lib.z1_init.restype = ctypes.c_int
        self._lib.z1_shutdown.restype = None
        self._lib.z1_write.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        self._lib.z1_read.argtypes = [ctypes.c_uint32]
        self._lib.z1_read.restype = ctypes.c_uint32
        self._lib.z1_busy.restype = ctypes.c_int
        self._lib.z1_wait.argtypes = [ctypes.c_uint32]
        self._lib.z1_wait.restype = ctypes.c_int
        if self._lib.z1_init() != 0:
            raise RuntimeError("z1_init failed")
        self.last_metrics = Metrics()
        self._m = 0
        self._n = 0
        self._k = 0

    def close(self) -> None:
        self._lib.z1_shutdown()

    def reset(self) -> None:
        self._lib.z1_shutdown()
        self._lib.z1_init()
        self.last_metrics = Metrics()

    def load_a(self, A: np.ndarray) -> None:
        A = np.asarray(A, dtype=np.int8)
        m, k = A.shape
        self._check(m, k)
        for mi in range(m):
            for ki in range(k):
                addr = A_BASE + mi * STRIDE + ki
                self._lib.z1_write(addr, int(A[mi, ki]) & 0xFF)

    def load_b(self, B: np.ndarray) -> None:
        B = np.asarray(B, dtype=np.int8)
        k, n = B.shape
        self._check(n, k)
        for ki in range(k):
            for ni in range(n):
                addr = B_BASE + ni * STRIDE + ki
                self._lib.z1_write(addr, int(B[ki, ni]) & 0xFF)

    def load_c(self, C: np.ndarray) -> None:
        C = np.asarray(C, dtype=np.int32)
        m, n = C.shape
        self._check(m, n)
        for mi in range(m):
            for ni in range(n):
                addr = C_BASE + (mi * STRIDE + ni) * 4
                self._lib.z1_write(addr, ctypes.c_uint32(int(C[mi, ni])).value)

    def store_c(self, m: int, n: int) -> np.ndarray:
        out = np.zeros((m, n), dtype=np.int32)
        for mi in range(m):
            for ni in range(n):
                addr = C_BASE + (mi * STRIDE + ni) * 4
                raw = self._lib.z1_read(addr)
                out[mi, ni] = ctypes.c_int32(raw).value
        return out

    def matmul(self, m: int, n: int, k: int) -> np.ndarray:
        self._run(OP_MATMUL, m, n, k, op_name="matmul")
        return self.store_c(m, n)

    def relu(self, m: int, n: int) -> np.ndarray:
        self._run(OP_RELU, m, n, 1, op_name="relu")
        return self.store_c(m, n)

    def clear(self, m: int, n: int) -> None:
        self._run(OP_CLEAR, m, n, 1, op_name="clear")

    def _run(self, opcode: int, m: int, n: int, k: int, op_name: str) -> None:
        self._check(m, n, k)
        self._lib.z1_write(REG_DIM_M, m)
        self._lib.z1_write(REG_DIM_N, n)
        self._lib.z1_write(REG_DIM_K, k)
        self._lib.z1_write(REG_CTRL, (opcode << 4) | 1)
        waited = self._lib.z1_wait(2_000_000)
        if waited < 0:
            raise TimeoutError(f"Z1 timed out during {op_name} {m}x{n}x{k}")
        self.last_metrics = Metrics(
            cycles=int(self._lib.z1_read(REG_CYCLES)),
            macs=int(self._lib.z1_read(REG_MACS)),
            mem_reads=int(self._lib.z1_read(REG_MEM_RD)),
            mem_writes=int(self._lib.z1_read(REG_MEM_WR)),
            compute_cycles=int(self._lib.z1_read(REG_COMP_CYC)),
            m=m,
            n=n,
            k=k,
            op=op_name,
        )
        self._m, self._n, self._k = m, n, k

    @staticmethod
    def _check(*dims: int) -> None:
        for d in dims:
            if d < 0 or d > MAX_DIM:
                raise ValueError(f"dimension {d} outside 0..{MAX_DIM}")
