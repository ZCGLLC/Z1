"""Z1 v0.1 Python runtime.

Example
-------
>>> import numpy as np
>>> import z1
>>> z = z1.Accelerator()
>>> A = np.array([[1, 2], [3, 4]], dtype=np.int8)
>>> B = np.array([[5, 6], [7, 8]], dtype=np.int8)
>>> z.matmul(A, B)
"""

from .accelerator import Accelerator
from .metrics import Metrics, predicted_matmul_metrics
from .nn import Linear, Sequential, build_quantized_mlp, train_tiny_mlp
from .quantize import QuantParams, dequantize, quantize_symmetric, requantize_acc

__all__ = [
    "Accelerator",
    "Linear",
    "Metrics",
    "QuantParams",
    "Sequential",
    "build_quantized_mlp",
    "dequantize",
    "predicted_matmul_metrics",
    "quantize_symmetric",
    "requantize_acc",
    "train_tiny_mlp",
]

__version__ = "0.1.0"
