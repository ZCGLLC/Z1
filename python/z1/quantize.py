"""INT8 quantization helpers for Z1 inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


INT8_MIN = -128
INT8_MAX = 127


@dataclass
class QuantParams:
    scale: float
    zero_point: int = 0  # v0.1 uses symmetric quantization


def quantize_symmetric(x: np.ndarray, scale: float | None = None) -> tuple[np.ndarray, QuantParams]:
    x = np.asarray(x, dtype=np.float32)
    if scale is None:
        max_abs = float(np.max(np.abs(x))) if x.size else 0.0
        scale = (max_abs / INT8_MAX) if max_abs > 0 else 1.0
    q = np.clip(np.round(x / scale), INT8_MIN, INT8_MAX).astype(np.int8)
    return q, QuantParams(scale=float(scale))


def dequantize(q: np.ndarray, params: QuantParams) -> np.ndarray:
    return q.astype(np.float32) * np.float32(params.scale)


def requantize_acc(
    acc: np.ndarray,
    scale_a: float,
    scale_b: float,
    scale_out: float,
) -> np.ndarray:
    """Map INT32 accumulators of (a_int * b_int) back to INT8."""
    real_scale = (scale_a * scale_b) / scale_out if scale_out != 0 else 0.0
    q = np.clip(np.round(acc.astype(np.float64) * real_scale), INT8_MIN, INT8_MAX)
    return q.astype(np.int8)


def bias_to_acc_int(bias: np.ndarray, scale_w: float, scale_x: float) -> np.ndarray:
    """Quantize a float bias into the INT32 accumulator domain."""
    scale = scale_w * scale_x
    if scale == 0:
        return np.zeros_like(bias, dtype=np.int32)
    return np.round(np.asarray(bias, dtype=np.float32) / scale).astype(np.int32)
