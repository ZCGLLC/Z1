#!/usr/bin/env python3
"""Reproduce Z1 v0.1 GEMM benchmarks vs a NumPy INT32 reference."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import z1
from z1.metrics import predicted_matmul_metrics


SHAPES = [
    (4, 4, 4),
    (8, 8, 8),
    (16, 16, 16),
    (32, 32, 32),
    (5, 7, 13),
    (16, 4, 32),
]


def main() -> None:
    accel = z1.Accelerator()
    rng = np.random.default_rng(0)
    rows = []
    print(f"backend={accel.backend_name}")
    print(f"{'shape':>14}  {'cycles':>8}  {'macs':>8}  {'util':>8}  {'opc':>7}  {'match':>5}")
    for m, n, k in SHAPES:
        A = rng.integers(-64, 64, size=(m, k), dtype=np.int8)
        B = rng.integers(-64, 64, size=(k, n), dtype=np.int8)
        t0 = time.perf_counter()
        C = accel.matmul(A, B)
        wall = time.perf_counter() - t0
        golden = A.astype(np.int32) @ B.astype(np.int32)
        match = bool(np.array_equal(C, golden))
        met = accel.last_metrics
        pred = predicted_matmul_metrics(m, n, k)
        rec = {
            "shape": [m, n, k],
            "backend": accel.backend_name,
            "cycles": met.cycles,
            "predicted_cycles": pred.cycles,
            "macs": met.macs,
            "array_utilization": met.array_utilization,
            "ops_per_cycle": met.ops_per_cycle,
            "mem_reads": met.mem_reads,
            "mem_writes": met.mem_writes,
            "wall_s": wall,
            "match": match,
        }
        rows.append(rec)
        print(
            f"{m:2d}x{n:2d}x{k:<2d}        {met.cycles:8d}  {met.macs:8d}  "
            f"{100*met.array_utilization:7.1f}%  {met.ops_per_cycle:7.3f}  "
            f"{'PASS' if match else 'FAIL':>5}"
        )
        if not match:
            raise SystemExit("benchmark mismatch against NumPy")

    out = Path("build/benchmarks.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")

    # Competitive-thesis numbers for a full 32x32x32 tile-aligned GEMM.
    aligned = next(r for r in rows if r["shape"] == [32, 32, 32])
    print()
    print("32x32x32 INT8 GEMM (tile-aligned, output-stationary)")
    print(f"  array utilization {100*aligned['array_utilization']:.1f}%  (compute-phase)")
    print(f"  ops/cycle         {aligned['ops_per_cycle']:.3f}  (incl. writeback)")
    print("  peak             16 MACs/cycle = 32 ops/cycle")


if __name__ == "__main__":
    main()
