"""Offline rounding profiles for reproducible integer checkpoints."""

import numpy as np

from tokenscope.cpu_reference import SHIFT_W


def quantize_rows(weights, *, model_type):
    """Round once on the host. The published Llama and Qwen roots use different precisions."""
    llama = model_type == "llama"
    dtype = np.float32 if llama else np.float64
    w = np.asarray(weights, dtype=dtype)
    maximum = np.abs(w).max(axis=1)
    if not np.isfinite(maximum).all():
        raise ValueError("non-finite weight")
    if llama:
        scale = np.where(maximum > 0, maximum / np.float32(127), np.float32(1e-8))
    else:
        scale = np.maximum(maximum, 1e-7) / 127.0
    integers = np.rint(w / scale[:, None]).clip(-127, 127).astype(np.int8)
    multipliers = np.rint(scale * (1 << SHIFT_W)).clip(1, (1 << 30) - 1).astype(np.int32)
    return integers, multipliers
