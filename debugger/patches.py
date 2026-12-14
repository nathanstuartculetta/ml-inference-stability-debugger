"""Stability and memory patches for transformer inference pipelines.

Patch #1: Tensor lifecycle cleanup & explicit garbage collection.
Patch #2: FP16 underflow/overflow scale guard, FP32 softmax upcast, and deterministic seeding.
"""

import gc
import math
import random
from typing import Any, List

import numpy as np


def set_deterministic_seed(seed: int, torch_module: Any = None) -> None:
    """Lock Python, NumPy, and (if installed) PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    if torch_module is not None:
        torch_module.manual_seed(seed)
        if torch_module.cuda.is_available():
            torch_module.cuda.manual_seed_all(seed)
        try:
            torch_module.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def release_step_buffers(
    buffer_list: List[Any],
    max_window: int = 2,
    torch_module: Any = None,
    force_gc: bool = False,
) -> None:
    """Patch #1: Enforce bounded buffer retention and reclaim unreferenced allocations."""
    if len(buffer_list) > max_window:
        del buffer_list[:-max_window]
    if force_gc:
        gc.collect()
        if torch_module is not None and torch_module.cuda.is_available():
            torch_module.cuda.empty_cache()


def stable_attention_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    precision: str = "fp16",
    logit_clip: float = 40.0,
) -> np.ndarray:
    """Patch #2 (NumPy): Upcast attention logits to FP32 with max-shift & clamping."""
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)
    q32 = q.astype(np.float32, copy=False)
    k32 = k.astype(np.float32, copy=False)
    v32 = v.astype(np.float32, copy=False)

    scores = np.matmul(q32, np.swapaxes(k32, -1, -2)) * scale
    scores = np.clip(scores, -logit_clip, logit_clip)
    scores_shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores_shifted)
    probs = exp_scores / np.maximum(np.sum(exp_scores, axis=-1, keepdims=True), 1e-12)
    out = np.matmul(probs, v32)

    if precision == "fp16":
        out = np.clip(out, -65000.0, 65000.0).astype(np.float16)
    return out


def stable_attention_torch(
    q: Any,
    k: Any,
    v: Any,
    torch_module: Any,
    precision: str = "fp16",
    logit_clip: float = 40.0,
) -> Any:
    """Patch #2 (PyTorch): Upcast attention logits to FP32 with clamping & safe FP16 cast."""
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)
    q32 = q.float()
    k32 = k.float()
    v32 = v.float()

    scores = torch_module.matmul(q32, k32.transpose(-1, -2)) * scale
    scores = torch_module.clamp(scores, min=-logit_clip, max=logit_clip)
    probs = torch_module.softmax(scores, dim=-1)
    out = torch_module.matmul(probs, v32)

    if precision == "fp16":
        out = torch_module.clamp(out, min=-65000.0, max=65000.0).half()
    return out
