#!/usr/bin/env python3
"""Run a tiny 4-class visual MLP on the Z1 accelerator.

The network is 16 → 8 (ReLU) → 4 and classifies noisy 4×4 spatial templates
(vertical bar, horizontal bar, diagonal, box). Weights are trained in
NumPy, quantized to INT8, then executed as GEMM + ReLU on Z1.
"""

from __future__ import annotations

import numpy as np

import z1
from z1.nn import _templates


def accuracy(model, x, y, accel) -> float:
    preds = [int(model.predict(x[i], accel)) for i in range(len(x))]
    return float(np.mean(np.array(preds) == y))


def main() -> None:
    rng = np.random.default_rng(7)
    print("Z1 v0.1  —  tiny MLP inference")
    print("=" * 48)

    w1, b1, w2, b2, x_train, y_train = z1.train_tiny_mlp(
        rng, n_samples=256, steps=400, lr=0.08
    )
    model = z1.build_quantized_mlp(w1, b1, w2, b2, x_train)
    accel = z1.Accelerator()
    print(f"backend           {accel.backend_name}")
    print(f"layers             16 → 8 ReLU → 4")
    print()

    train_acc = accuracy(model, x_train, y_train, accel)
    templates = _templates(16, 4)
    labels = ["vertical", "horizontal", "diagonal", "box"]

    print(f"train accuracy     {100.0 * train_acc:.1f}%")
    print()
    print("template inference")
    print("-" * 48)
    correct = 0
    for cls, name in enumerate(labels):
        pred = int(model.predict(templates[cls], accel))
        ok = pred == cls
        correct += int(ok)
        print(f"  {name:12s}  predicted={labels[pred]:12s}  {'PASS' if ok else 'FAIL'}")

    print()
    print("last GEMM metrics (fc2)")
    print(model.last_metrics[-1].format())
    print()
    print(f"demonstration      {correct}/4 templates correct")
    if train_acc < 0.75 or correct < 3:
        raise SystemExit("inference quality below prototype threshold")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
