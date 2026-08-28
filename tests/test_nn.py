from __future__ import annotations

import numpy as np
import pytest

import z1


def test_quantized_mlp_beats_chance():
    rng = np.random.default_rng(42)
    w1, b1, w2, b2, x, y = z1.train_tiny_mlp(rng, n_samples=200, steps=250)
    model = z1.build_quantized_mlp(w1, b1, w2, b2, x)
    try:
        accel = z1.Accelerator(backend="rtl")
    except (OSError, FileNotFoundError, RuntimeError):
        accel = z1.Accelerator(backend="functional")

    preds = []
    for i in range(len(x)):
        preds.append(int(model.predict(x[i], accel)))
    acc = float(np.mean(np.array(preds) == y))
    assert acc >= 0.75, f"accuracy {acc:.3f} too low to prove the workload"


def test_layer_matches_numpy_int_reference():
    rng = np.random.default_rng(0)
    w = rng.integers(-20, 21, size=(4, 8), dtype=np.int8)
    x = rng.integers(-20, 21, size=(8, 3), dtype=np.int8)
    accel = z1.Accelerator(backend="functional")
    C = accel.matmul(w, x)
    np.testing.assert_array_equal(C, w.astype(np.int32) @ x.astype(np.int32))
    R = accel.relu(C)
    np.testing.assert_array_equal(R, np.maximum(C, 0))
