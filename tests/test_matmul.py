from __future__ import annotations

import numpy as np
import pytest

import z1
from z1.metrics import predicted_matmul_metrics
from z1.params import MAX_DIM


def _accel_backends():
    backends = ["functional"]
    try:
        z1.Accelerator(backend="rtl")
        backends.append("rtl")
    except (OSError, FileNotFoundError, RuntimeError):
        pass
    return backends


@pytest.fixture(params=_accel_backends())
def accel(request):
    return z1.Accelerator(backend=request.param)


def test_4x4_known(accel):
    A = np.arange(16, dtype=np.int8).reshape(4, 4)
    B = np.eye(4, dtype=np.int8)
    C = accel.matmul(A, B)
    np.testing.assert_array_equal(C, A.astype(np.int32))


def test_random_matmul_matches_numpy(accel):
    rng = np.random.default_rng(0)
    for m, n, k in [(1, 1, 1), (4, 4, 4), (5, 7, 3), (8, 8, 8), (16, 9, 11), (3, 5, 17)]:
        A = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
        B = rng.integers(-128, 128, size=(k, n), dtype=np.int8)
        C = accel.matmul(A, B)
        golden = A.astype(np.int32) @ B.astype(np.int32)
        np.testing.assert_array_equal(C, golden, err_msg=f"{m}x{n}x{k} {accel.backend_name}")


def test_negative_products(accel):
    A = np.array([[-128, 127]], dtype=np.int8)
    B = np.array([[-128], [127]], dtype=np.int8)
    C = accel.matmul(A, B)
    assert C[0, 0] == (-128) * (-128) + 127 * 127


def test_relu(accel):
    X = np.array([[-3, 0, 4], [9, -1, -100]], dtype=np.int32)
    Y = accel.relu(X)
    np.testing.assert_array_equal(Y, np.maximum(X, 0))


def test_cycle_model_matches_rtl():
    try:
        accel = z1.Accelerator(backend="rtl")
    except (OSError, FileNotFoundError, RuntimeError):
        pytest.skip("RTL library not built")
    rng = np.random.default_rng(1)
    for m, n, k in [(4, 4, 4), (5, 7, 3), (8, 4, 1), (16, 16, 8)]:
        A = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
        B = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
        accel.matmul(A, B)
        pred = predicted_matmul_metrics(m, n, k)
        got = accel.last_metrics
        assert got.macs == pred.macs, (m, n, k, got.macs, pred.macs)
        assert got.cycles == pred.cycles, (m, n, k, got.cycles, pred.cycles)
        assert got.mem_reads == pred.mem_reads
        assert got.mem_writes == pred.mem_writes


def test_host_tiling(accel):
    rng = np.random.default_rng(2)
    m = n = k = MAX_DIM + 4
    A = rng.integers(-4, 5, size=(m, k), dtype=np.int8)
    B = rng.integers(-4, 5, size=(k, n), dtype=np.int8)
    C = accel.matmul(A, B)
    golden = A.astype(np.int32) @ B.astype(np.int32)
    np.testing.assert_array_equal(C, golden)
