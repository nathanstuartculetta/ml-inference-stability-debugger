"""Baseline (unpatched) vs. Patched transformer inference harness.

Reproduces three concrete inference failure classes on synthetic prompt batches:
1. Unbounded tensor/graph retention causing monotonically growing memory usage.
2. Naive FP16 attention exp() overflow producing silent NaNs on outlier activations.
3. Unseeded execution causing nondeterministic outputs across identical runs.
"""

import gc
import math
import time
import tracemalloc
from typing import Any, List, Optional, Tuple

import numpy as np

from .config import BenchmarkConfig, RunResult
from .patches import (
    release_step_buffers,
    set_deterministic_seed,
    stable_attention_numpy,
    stable_attention_torch,
)


def _resolve_backend(requested: str) -> Tuple[str, Optional[Any], str]:
    """Select execution backend ('torch' or 'numpy') and device string."""
    if requested not in {"auto", "torch", "numpy"}:
        raise ValueError(f"Unknown backend '{requested}'. Choose 'auto', 'torch', or 'numpy'.")
    if requested in {"auto", "torch"}:
        try:
            import torch  # type: ignore

            device = "cuda" if torch.cuda.is_available() else "cpu"
            return "torch", torch, device
        except ImportError:
            if requested == "torch":
                raise RuntimeError("PyTorch backend requested, but 'torch' is not installed.")
    return "numpy", None, "cpu"


def _make_batch_numpy(
    cfg: BenchmarkConfig,
    step: int,
    rng: np.random.Generator,
    inject_nondeterminism: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = (cfg.batch_size, cfg.num_heads, cfg.seq_len, cfg.hidden_dim // cfg.num_heads)
    dtype = np.float16 if cfg.precision == "fp16" else np.float32
    q = rng.standard_normal(shape).astype(np.float32)
    k = rng.standard_normal(shape).astype(np.float32)
    v = rng.standard_normal(shape).astype(np.float32)

    if step == cfg.outlier_step:
        q = q * cfg.outlier_scale
        k = k * cfg.outlier_scale

    if inject_nondeterminism:
        jitter = np.random.default_rng().standard_normal(shape).astype(np.float32) * 0.05
        q = q + jitter

    return q.astype(dtype), k.astype(dtype), v.astype(dtype)


def _naive_attention_numpy(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Deliberately unpatched FP16 attention: overflows exp() > 65,504 on large logits."""
    head_dim = q.shape[-1]
    scale = np.array(1.0 / math.sqrt(head_dim), dtype=q.dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
        exp_scores = np.exp(scores)
        denom = np.sum(exp_scores, axis=-1, keepdims=True)
        probs = exp_scores / denom
        return np.matmul(probs, v)


def _run_numpy_loop(cfg: BenchmarkConfig, patched: bool) -> Tuple[RunResult, np.ndarray]:
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()

    if patched:
        set_deterministic_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    retained_buffers: List[Any] = []
    step_mem_mb: List[float] = []
    nan_steps: List[int] = []
    last_out = np.zeros((1,), dtype=np.float32)

    for step in range(1, cfg.steps + 1):
        q, k, v = _make_batch_numpy(cfg, step, rng, inject_nondeterminism=not patched)
        if patched:
            out = stable_attention_numpy(q, k, v, precision=cfg.precision)
            retained_buffers.append(out)
            release_step_buffers(retained_buffers, max_window=1, force_gc=(step % 8 == 0))
        else:
            out = _naive_attention_numpy(q, k, v)
            retained_buffers.append((q, k, v, out.copy()))

        if not np.all(np.isfinite(out)):
            nan_steps.append(step)

        current_bytes, _ = tracemalloc.get_traced_memory()
        step_mem_mb.append(round(current_bytes / (1024 * 1024), 4))
        last_out = out.astype(np.float32)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0

    checksum = float(np.nanmean(last_out)) if np.any(np.isfinite(last_out)) else float("nan")
    result = RunResult(
        mode="patched" if patched else "baseline",
        backend="numpy",
        device="cpu",
        peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
        step_memory_mb=step_mem_mb,
        nan_count=len(nan_steps),
        nan_steps=nan_steps,
        elapsed_sec=round(elapsed, 4),
        final_checksum=round(checksum, 6) if math.isfinite(checksum) else float("nan"),
    )
    return result, last_out


def _tensor_storage_bytes(tensor: Any) -> int:
    """Return exact backing storage size in bytes for a PyTorch tensor."""
    return int(tensor.untyped_storage().nbytes())


def _run_torch_loop(cfg: BenchmarkConfig, patched: bool, torch_mod: Any, device: str) -> Tuple[RunResult, np.ndarray]:
    gc.collect()
    use_cuda = device == "cuda"
    if use_cuda:
        torch_mod.cuda.empty_cache()
        torch_mod.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    if patched:
        set_deterministic_seed(cfg.seed, torch_module=torch_mod)
    gen = torch_mod.Generator(device="cpu").manual_seed(cfg.seed)

    # Unseeded generator for baseline stochastic drift
    unseeded_gen = torch_mod.Generator(device="cpu")
    unseeded_gen.seed()

    head_dim = cfg.hidden_dim // cfg.num_heads
    shape = (cfg.batch_size, cfg.num_heads, cfg.seq_len, head_dim)

    # Xavier-scaled projection preserves unit variance on normal steps so outlier_step isolates FP16 overflow cleanly
    proj_w = (torch_mod.randn((head_dim, head_dim), generator=gen, dtype=torch_mod.float32) / math.sqrt(head_dim)).to(device)
    proj_w.requires_grad_(not patched)
    weight_bytes = _tensor_storage_bytes(proj_w)

    retained_buffers: List[Any] = []
    retained_bytes_list: List[int] = []
    step_mem_mb: List[float] = []
    nan_steps: List[int] = []
    last_out_np = np.zeros((1,), dtype=np.float32)

    for step in range(1, cfg.steps + 1):
        q = torch_mod.randn(shape, generator=gen, dtype=torch_mod.float32).to(device)
        k = torch_mod.randn(shape, generator=gen, dtype=torch_mod.float32).to(device)
        v = torch_mod.randn(shape, generator=gen, dtype=torch_mod.float32).to(device)

        if step == cfg.outlier_step:
            q = q * cfg.outlier_scale
            k = k * cfg.outlier_scale

        seen_storages = set()
        step_saved_bytes = [0]

        def pack_hook(t: Any) -> Any:
            st = t.untyped_storage()
            key = (st.data_ptr(), st.nbytes())
            if key not in seen_storages:
                seen_storages.add(key)
                step_saved_bytes[0] += int(st.nbytes())
            return t

        def unpack_hook(t: Any) -> Any:
            return t

        if not patched:
            with torch_mod.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
                jitter = torch_mod.randn(shape, generator=unseeded_gen, dtype=torch_mod.float32).to(device) * 0.05
                q_proj = torch_mod.matmul(q + jitter, proj_w)
                if cfg.precision == "fp16":
                    q_t = q_proj.half()
                    k_t = k.half()
                    v_t = v.half()
                    scores = (torch_mod.matmul(q_t.float(), k_t.float().transpose(-1, -2)) / math.sqrt(head_dim)).half()
                    exp_scores = torch_mod.exp(scores)
                    probs = exp_scores / exp_scores.sum(dim=-1, keepdim=True)
                    out = torch_mod.matmul(probs.float(), v_t.float()).half()
                else:
                    scores = torch_mod.matmul(q_proj, k.transpose(-1, -2)) / math.sqrt(head_dim)
                    probs = torch_mod.softmax(scores, dim=-1)
                    out = torch_mod.matmul(probs, v)

            # Leak: retain autograd-connected tensors & intermediate copies across steps
            retained_buffers.append((q_proj, k, v, out))
            step_retained_bytes = (
                _tensor_storage_bytes(q_proj)
                + _tensor_storage_bytes(k)
                + _tensor_storage_bytes(v)
                + _tensor_storage_bytes(out)
                + step_saved_bytes[0]
            )
            retained_bytes_list.append(step_retained_bytes)
            out_check = out.detach().float()
        else:
            with torch_mod.inference_mode():
                with torch_mod.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
                    q_proj = torch_mod.matmul(q, proj_w)
                    out = stable_attention_torch(
                        q_proj, k, v, torch_module=torch_mod, precision=cfg.precision
                    )
            retained_buffers.append(out.detach())
            retained_bytes_list.append(_tensor_storage_bytes(out) + step_saved_bytes[0])
            if len(retained_bytes_list) > 1:
                del retained_bytes_list[:-1]
            release_step_buffers(
                retained_buffers,
                max_window=1,
                torch_module=torch_mod,
                force_gc=(step % 8 == 0),
            )
            out_check = out.detach().float()

        if not bool(torch_mod.isfinite(out_check).all().item()):
            nan_steps.append(step)

        if use_cuda:
            mem_mb = torch_mod.cuda.memory_allocated() / (1024 * 1024)
        else:
            mem_mb = (weight_bytes + sum(retained_bytes_list)) / (1024 * 1024)
        step_mem_mb.append(round(mem_mb, 4))
        last_out_np = out_check.cpu().numpy()

    if use_cuda:
        peak_mb = torch_mod.cuda.max_memory_allocated() / (1024 * 1024)
    else:
        peak_mb = max(step_mem_mb) if step_mem_mb else 0.0

    elapsed = time.perf_counter() - t0
    checksum = float(np.nanmean(last_out_np)) if np.any(np.isfinite(last_out_np)) else float("nan")
    result = RunResult(
        mode="patched" if patched else "baseline",
        backend="torch",
        device=device,
        peak_memory_mb=round(peak_mb, 4),
        step_memory_mb=step_mem_mb,
        nan_count=len(nan_steps),
        nan_steps=nan_steps,
        elapsed_sec=round(elapsed, 4),
        final_checksum=round(checksum, 6) if math.isfinite(checksum) else float("nan"),
    )
    return result, last_out_np


def _execute_with_determinism_check(cfg: BenchmarkConfig, patched: bool) -> RunResult:
    backend, torch_mod, device = _resolve_backend(cfg.backend)
    if backend == "torch":
        res1, out1 = _run_torch_loop(cfg, patched=patched, torch_mod=torch_mod, device=device)
        _, out2 = _run_torch_loop(cfg, patched=patched, torch_mod=torch_mod, device=device)
    else:
        res1, out1 = _run_numpy_loop(cfg, patched=patched)
        _, out2 = _run_numpy_loop(cfg, patched=patched)

    both_finite = bool(np.all(np.isfinite(out1)) and np.all(np.isfinite(out2)))
    if both_finite:
        max_diff = float(np.max(np.abs(out1 - out2)))
        res1.max_abs_diff = round(max_diff, 8)
        res1.deterministic = bool(np.allclose(out1, out2, atol=1e-6, rtol=1e-5))
    else:
        res1.max_abs_diff = float("nan")
        res1.deterministic = False
    return res1


def run_baseline(cfg: BenchmarkConfig) -> RunResult:
    """Execute the unpatched baseline inference loop and verify determinism."""
    return _execute_with_determinism_check(cfg, patched=False)


def run_patched(cfg: BenchmarkConfig) -> RunResult:
    """Execute the patched inference loop (Patch #1 + Patch #2) and verify determinism."""
    return _execute_with_determinism_check(cfg, patched=True)
