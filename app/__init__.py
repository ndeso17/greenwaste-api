"""GreenWaste API application package."""

from __future__ import annotations

import os

__version__ = "0.1.0"

# Native BLAS/OpenMP runtimes latch their thread budget at import time. Setting
# it here (before numpy/onnxruntime are imported) keeps CPU usage predictable
# when GREENWASTE_ONNX_*_OP_THREADS is configured in .env or the environment.
_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_THREAD_BUDGET = os.environ.get("GREENWASTE_ONNX_INTRA_OP_THREADS") or os.environ.get(
    "GREENWASTE_ONNX_INTER_OP_THREADS"
)
if _THREAD_BUDGET:
    for _variable in _THREAD_ENV_VARS:
        os.environ.setdefault(_variable, _THREAD_BUDGET)
