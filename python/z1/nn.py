"""Tiny INT8 neural-network layers that execute GEMM on Z1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .accelerator import Accelerator
from .quantize import bias_to_acc_int, quantize_symmetric, requantize_acc


@dataclass
class Linear:
    """Fully-connected layer: y = W @ x + b, with optional ReLU.

    W is stored as [out_features, in_features] (same as typical PyTorch).
    """

    weight_q: np.ndarray
    weight_scale: float
    bias_int: np.ndarray
    out_scale: float
    relu: bool = False
    name: str = "linear"

    @classmethod
    def from_float(
        cls,
        weight: np.ndarray,
        bias: np.ndarray | None,
        input_scale: float,
        out_scale: float | None = None,
        relu: bool = False,
        name: str = "linear",
    ) -> tuple["Linear", float]:
        wq, wq_p = quantize_symmetric(weight)
        w = np.asarray(weight, dtype=np.float32)
        if out_scale is None:
            fan_in = max(w.shape[1], 1)
            est = float(np.max(np.abs(w))) * np.sqrt(fan_in) * input_scale
            out_scale = est / 127.0 if est > 0 else 1.0
        b = np.zeros(w.shape[0], dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
        b_int = bias_to_acc_int(b, wq_p.scale, input_scale)
        layer = cls(
            weight_q=wq,
            weight_scale=wq_p.scale,
            bias_int=b_int,
            out_scale=float(out_scale),
            relu=relu,
            name=name,
        )
        return layer, float(out_scale)

    def forward(
        self,
        x_q: np.ndarray,
        x_scale: float,
        accel: Accelerator,
    ) -> tuple[np.ndarray, float]:
        x_q = np.asarray(x_q, dtype=np.int8)
        if x_q.ndim == 1:
            x_q = x_q.reshape(-1, 1)
            squeeze = True
        else:
            squeeze = False
        # W[out,in] @ X[in,batch] = Y[out,batch]
        acc = accel.matmul(self.weight_q, x_q)
        acc = acc + self.bias_int.reshape(-1, 1)
        if self.relu:
            acc = accel.relu(acc)
        y = requantize_acc(acc, self.weight_scale, x_scale, self.out_scale)
        if squeeze:
            y = y.reshape(-1)
        return y, self.out_scale


class Sequential:
    def __init__(self, layers: list[Linear], input_scale: float) -> None:
        self.layers = layers
        self.input_scale = input_scale
        self.last_metrics: list = []

    def forward(self, x: np.ndarray, accel: Accelerator) -> np.ndarray:
        x_q, _ = quantize_symmetric(x, scale=self.input_scale)
        scale = self.input_scale
        self.last_metrics = []
        y = x_q
        for layer in self.layers:
            y, scale = layer.forward(y, scale, accel)
            self.last_metrics.append(accel.last_metrics)
        return y

    def predict(self, x: np.ndarray, accel: Accelerator) -> np.ndarray:
        logits = self.forward(x, accel)
        if logits.ndim == 1:
            return np.int64(np.argmax(logits))
        return np.argmax(logits, axis=0)


def train_tiny_mlp(
    rng: np.random.Generator,
    n_samples: int = 256,
    input_dim: int = 16,
    hidden: int = 8,
    n_classes: int = 4,
    steps: int = 400,
    lr: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train a 16→8→4 MLP on four noisy 4x4 spatial templates."""
    templates = _templates(input_dim, n_classes)
    x, y = _make_dataset(rng, templates, n_samples)
    w1 = rng.normal(0, 0.3, size=(hidden, input_dim)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = rng.normal(0, 0.3, size=(n_classes, hidden)).astype(np.float32)
    b2 = np.zeros(n_classes, dtype=np.float32)

    def relu(v):
        return np.maximum(v, 0.0)

    for _ in range(steps):
        idx = rng.integers(0, n_samples, size=32)
        xb, yb = x[idx], y[idx]
        h = relu(xb @ w1.T + b1)
        logits = h @ w2.T + b2
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / exp.sum(axis=1, keepdims=True)
        onehot = np.zeros_like(prob)
        onehot[np.arange(len(yb)), yb] = 1.0
        dlogits = (prob - onehot) / len(yb)
        dw2 = dlogits.T @ h
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ w2
        dh *= (h > 0).astype(np.float32)
        dw1 = dh.T @ xb
        db1 = dh.sum(axis=0)
        w2 -= lr * dw2
        b2 -= lr * db2
        w1 -= lr * dw1
        b1 -= lr * db1

    return w1, b1, w2, b2, x, y


def _templates(input_dim: int, n_classes: int) -> np.ndarray:
    side = int(np.sqrt(input_dim))
    t = np.zeros((n_classes, side, side), dtype=np.float32)
    t[0, :, side // 2] = 1.0  # vertical bar
    t[1, side // 2, :] = 1.0  # horizontal bar
    t[2] = np.eye(side)  # diagonal
    t[3, 0, :] = 1.0
    t[3, -1, :] = 1.0
    t[3, :, 0] = 1.0
    t[3, :, -1] = 1.0  # box
    return t.reshape(n_classes, input_dim)


def _make_dataset(rng, templates, n_samples):
    n_classes, dim = templates.shape
    y = rng.integers(0, n_classes, size=n_samples)
    x = templates[y] + rng.normal(0, 0.25, size=(n_samples, dim)).astype(np.float32)
    return x.astype(np.float32), y.astype(np.int64)


def build_quantized_mlp(
    w1, b1, w2, b2, x_train: np.ndarray
) -> Sequential:
    """Calibrate INT8 scales from float activations on the training set."""
    x_train = np.asarray(x_train, dtype=np.float32)
    _, x_p = quantize_symmetric(x_train)
    h = np.maximum(x_train @ np.asarray(w1, dtype=np.float32).T + np.asarray(b1, dtype=np.float32), 0.0)
    logits = h @ np.asarray(w2, dtype=np.float32).T + np.asarray(b2, dtype=np.float32)
    _, h_p = quantize_symmetric(h)
    _, y_p = quantize_symmetric(logits)
    l1, s1 = Linear.from_float(w1, b1, x_p.scale, out_scale=h_p.scale, relu=True, name="fc1")
    l2, _ = Linear.from_float(w2, b2, s1, out_scale=y_p.scale, relu=False, name="fc2")
    return Sequential([l1, l2], input_scale=x_p.scale)
