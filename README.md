# Reproducible Python ML Inference Stability Debugger

![Empirically Measured PyTorch Transformer Benchmark](assets/benchmark_diagnostic.png)

A standalone **PyTorch & NumPy** CLI test harness for reproducing, isolating, and verifying fixes for **FP16 numerical overflow (`NaN` logits)**, **autograd tensor memory leaks**, and **nondeterministic execution** in transformer inference pipelines.

- **Portfolio Website:** [nathanstuartculetta.github.io](https://nathanstuartculetta.github.io)
- **Case Study Write-Up:** [Case Studies & Methodology](https://nathanstuartculetta.github.io/generic.html#project-ml-debugger)
- **Author:** Nathan Stuart Culetta (Toronto, ON, Canada)

---

## Empirically Verified Results (`benchmarks/verified_benchmark.json`)

Measured directly by `python -m debugger.transformer_benchmark` on **PyTorch `2.2.2+cu121` (CPU)** using a 3-layer PyTorch `MiniCausalTransformer` (`nn.Module`, `d_model=128`, `4` heads, `ffn_mult=4`, `vocab_size=1024`, **863,872 parameters / 3.30 MB FP32 weights**) across **64 inference steps** (`batch_size=4`, `seq_len=32`, `precision=fp16`, `seed=42`, outlier attention logit spike injected at step 48):

| Metric | Baseline (Unpatched) | Patched (`inference_mode` + FP32 Softmax) | Measured Delta |
| :--- | :---: | :---: | :---: |
| **Peak Tracked Tensor Memory** *(weights + retained outputs + autograd saved tensors)* | 29.99 MB | **3.80 MB** | **-87.3%** |
| **Single-Step Active Memory** *(Step-1 autograd overhead alone, before multi-step leak)* | 9.97 MB | **3.80 MB** | **-61.9%** |
| **FP16 `NaN` / `Inf` Steps Detected** | 1 (`step 48`) | **0** | **Eliminated** |
| **64-Step Wall-Clock Runtime** | 3.438 s | **1.396 s** | **2.46x faster** |
| **Cross-Run Determinism (`torch.allclose`)** | `False` | **`True`** | **100% reproducible** |
| **Automated Unit Test Suite (`pytest`)** | — | **105 / 105 passing** | **100 deterministic cases + 5 regression/CLI tests** |

> **Methodology & Transparency Note:** On CPU, live tensor memory is measured byte-accurately via `torch.autograd.graph.saved_tensors_hooks` combined with model parameter and retained-output storage sizes; on CUDA hardware, the exact same benchmark script automatically switches to `torch.cuda.memory_allocated()` and `torch.cuda.max_memory_allocated()`. For live GPU testing on an ungated Hugging Face LLM (`Qwen/Qwen2.5-0.5B`), see `notebooks/colab_t4_qwen_benchmark.py`.

---

## 1. Problem & Data Scope

Production PyTorch inference scripts routinely fail in three subtle ways that pass superficial smoke tests:

1. **Autograd Graph Retention Leak:** Running inference without `torch.inference_mode()` while logging scalar metrics like `logits.mean()` without `.item()` or `.detach()` keeps the entire backward computation graph alive in memory across steps.
2. **Silent FP16 Attention Overflow (`NaN`):** Computing unshifted `exp(Q @ K^T / sqrt(d))` directly in `float16` overflows `65,504` under activation outlier spikes, producing `inf / inf = NaN` logits.
3. **Unseeded Nondeterminism:** Uncontrolled stochastic state introduces silent cross-run drift, breaking regression verification.

All benchmark inputs use deterministic synthetic token batches (`seed=42`) with controlled outlier injection at step 48 so any engineer can reproduce every reported metric on a standard laptop in under 2 seconds without gated weights.

---

## 2. Baseline & Metric Selection

Rather than optimizing raw tokens/second alone, every patch is evaluated against the unpatched baseline across four strict invariants:

- **Peak & Step-1 Tracked Tensor Memory (MB / VRAM):** Separates single-step autograd overhead (`9.97 MB -> 3.80 MB`) from rolling graph-leak accumulation (`29.99 MB -> 3.80 MB`).
- **Zero Non-Finite Outputs (`NaN` / `Inf` count = 0):** Silent numerical drift is far more expensive than an immediate runtime crash because corrupted outputs propagate downstream undetected.
- **Deterministic Output Parity (`torch.allclose` / `np.array_equal`):** Verified both on the full 3-layer transformer pass and across **100 parameterized attention stability unit tests** spanning 10 seeds, 2 batch sizes, and 5 outlier scales up to `45x`.
- **Wall-Clock Inference Latency (`3.438s -> 1.396s`, `2.46x` speedup).**

---

## 3. Engineering Decisions & Patches Implemented

| Patch | Location | Mechanism & Verified Impact |
| :--- | :--- | :--- |
| **Patch #1: Inference Mode & Lifecycle Cleanup** | `debugger/transformer_benchmark.py`, `debugger/patches.py` | Wraps forward passes in `torch.inference_mode()`, converts logged scalars via `.item()`, bounds step buffer retention, and invokes periodic garbage collection / `torch.cuda.empty_cache()`. Cut Step-1 memory by **-61.9%**, peak memory by **-87.3%**, and runtime by **2.46x**. |
| **Patch #2: FP32 Attention Upcast & Seed Locking** | `debugger/transformer_benchmark.py`, `debugger/patches.py` | Upcasts attention dot-products and softmax to `float32` with logit clamping (`[-40, 40]`) before safely casting back to `float16`, while locking Python/NumPy/PyTorch RNG seeds. Eliminated Step-48 `NaN`s and passed **100/100** deterministic unit tests. |

---

## 4. Known Failure Modes & Production Next Steps

- **Weight-Dominated Short Batches:** On very short sequences or very large models where static weights dominate VRAM, percentage memory savings from activation cleanup shrink relative to model weight footprint.
- **Cross-GPU CUDA Kernel Variance:** Even with fixed RNG seeds, low-level fused CUDA kernels can exhibit minor floating-point ULP differences across distinct GPU architectures (e.g., Turing T4 vs. Ada Lovelace).
- **Production Next Step:** Run `pytest` and a hardware-specific memory ceiling check in CI before merging checkpoint or PyTorch upgrades.

---

## 5. How to Run Locally ("Stranger Test")

### Windows PowerShell
```powershell
git clone https://github.com/nathanstuartculetta/ml-inference-stability-debugger.git
cd ml-inference-stability-debugger
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run all 105 automated unit & regression checks
pytest

# 2. Reproduce the verified PyTorch MiniCausalTransformer benchmark & chart
python -m debugger.transformer_benchmark

# 3. Run the dual-backend CLI attention harness (NumPy or PyTorch)
python -m debugger.run --batch-size 16 --steps 64 --precision fp16 --benchmark
```

### Optional: Live NVIDIA Tesla T4 GPU Benchmark (Google Colab)
Open Google Colab (**Runtime -> Change runtime type -> T4 GPU**) and execute `notebooks/colab_t4_qwen_benchmark.py` to measure native CUDA VRAM savings on the ungated `Qwen/Qwen2.5-0.5B` model in FP16.

---

## Repository Structure

```text
ml-inference-stability-debugger/
├── assets/
│   └── benchmark_diagnostic.png         # Real matplotlib chart generated by transformer_benchmark.py
├── benchmarks/
│   └── verified_benchmark.json          # Exact logged JSON outputs from the verified PyTorch run
├── debugger/
│   ├── config.py                        # BenchmarkConfig & RunResult dataclasses
│   ├── engine.py                        # Dual-backend (PyTorch / NumPy) attention harness
│   ├── patches.py                       # Patch #1 (Lifecycle/GC) & Patch #2 (FP16 Guard/Seeding)
│   ├── plotting.py                      # Matplotlib chart generator for CLI attention harness
│   ├── run.py                           # CLI entry point (`python -m debugger.run`)
│   └── transformer_benchmark.py         # Real 3-layer PyTorch MiniCausalTransformer benchmark
├── notebooks/
│   └── colab_t4_qwen_benchmark.py       # Optional Google Colab T4 GPU benchmark (Qwen2.5-0.5B)
├── tests/
│   ├── test_determinism.py              # 100 parameterized deterministic stability & parity checks
│   ├── test_memory_and_patches.py       # Dual-backend NaN & leak regression checks
│   ├── test_transformer_benchmark.py    # PyTorch MiniCausalTransformer & artifact verification tests
│   └── test_cli.py                      # End-to-end CLI smoke test
├── .github/workflows/ci.yml             # Automated GitHub Actions CI (105 tests + benchmark smoke)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```
