#!/usr/bin/env python3
"""Minimal Z1 GEMM + ReLU smoke demo."""

from __future__ import annotations

import numpy as np

import z1


def main() -> None:
    z = z1.Accelerator()
    print(f"Z1 v0.1 backend: {z.backend_name}")
    print()

    A = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], dtype=np.int8)
    B = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int8)

    C = z.matmul(A, B)
    golden = A.astype(np.int32) @ B.astype(np.int32)
    print("A × I =")
    print(C)
    print("Expected:")
    print(golden)
    print("PASS" if np.array_equal(C, golden) else "FAIL")
    print()
    print(z.last_metrics.format())
    print()

    X = np.array([[-5, 3], [0, -9]], dtype=np.int32)
    Y = z.relu(X)
    print("ReLU:")
    print(Y)
    print("PASS" if np.array_equal(Y, np.maximum(X, 0)) else "FAIL")


if __name__ == "__main__":
    main()
