"""CLI entry point for running reproducible ML inference stability benchmarks.

Example:
    python -m debugger.run --model synthetic-transformer --batch-size 16 --precision fp16 --benchmark
"""

import argparse
import json
import os
import sys
from typing import Optional, Sequence

from .config import BenchmarkConfig
from .engine import run_baseline, run_patched
from .plotting import save_benchmark_plot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m debugger.run",
        description="Reproduce, isolate, and verify fixes for FP16 instability and memory leaks.",
    )
    parser.add_argument("--model", default="synthetic-transformer", help="Target model label for logging.")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size.")
    parser.add_argument("--seq-len", type=int, default=32, help="Sequence length per batch.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden dimension (divisible by 4).")
    parser.add_argument("--steps", type=int, default=64, help="Number of inference steps.")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16", help="Numerical precision.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--outlier-step", type=int, default=48, help="Step index to inject outlier logits.")
    parser.add_argument("--backend", choices=["auto", "torch", "numpy"], default="auto", help="Compute backend.")
    parser.add_argument("--benchmark", action="store_true", help="Run full baseline vs. patched comparison.")
    parser.add_argument("--json-out", default="", help="Optional path to save JSON benchmark metrics.")
    parser.add_argument("--plot-out", default="outputs/benchmark_diagnostic.png", help="Diagnostic chart path.")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating matplotlib diagnostic PNG.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = BenchmarkConfig(
        model_name=args.model,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        hidden_dim=args.hidden_dim,
        steps=args.steps,
        precision=args.precision,
        seed=args.seed,
        outlier_step=args.outlier_step,
        backend=args.backend,
    )

    print(f"[INFO] Initializing stability test harness (seed={cfg.seed}, precision={cfg.precision}, model={cfg.model_name})")

    if args.benchmark:
        baseline = run_baseline(cfg)
        nan_info = f"True (steps={baseline.nan_steps})" if baseline.nan_count > 0 else "False"
        print(
            f"[INFO] Baseline run (unpatched): Peak Memory: {baseline.peak_memory_mb:.2f} MB | "
            f"NaNs Detected: {nan_info} | Deterministic: {baseline.deterministic}"
        )
        print("[INFO] Applying Patch #1 (Tensor Lifecycle Cleanup & Garbage Collection)")
        print("[INFO] Applying Patch #2 (FP16 Overflow Scale Guard, FP32 Softmax Upcast & Deterministic Seeding)")
        patched = run_patched(cfg)

        saved_mb = baseline.peak_memory_mb - patched.peak_memory_mb
        reduction_pct = (saved_mb / baseline.peak_memory_mb * 100.0) if baseline.peak_memory_mb > 0 else 0.0
        print(
            f"[INFO] Patched run ({patched.backend}/{patched.device}): Peak Memory: {patched.peak_memory_mb:.2f} MB "
            f"(-{reduction_pct:.1f}%) | NaNs Detected: {patched.nan_count > 0} | Deterministic: {patched.deterministic}"
        )
        print(
            f"[BENCHMARK] Peak Memory: {baseline.peak_memory_mb:.2f} MB -> {patched.peak_memory_mb:.2f} MB "
            f"(-{reduction_pct:.1f}%) | Memory saved: {saved_mb:.2f} MB"
        )

        if not args.no_plot:
            saved_plot = save_benchmark_plot(baseline, patched, cfg, output_path=args.plot_out)
            print(f"[INFO] Diagnostic plot saved to {saved_plot}")

        if args.json_out:
            os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
            payload = {
                "config": cfg.__dict__,
                "baseline": baseline.to_dict(),
                "patched": patched.to_dict(),
                "memory_saved_mb": round(saved_mb, 4),
                "memory_reduction_pct": round(reduction_pct, 2),
            }
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print(f"[INFO] JSON report written to {args.json_out}")

        if patched.nan_count > 0 or not patched.deterministic:
            print("[FAIL] Patched inference failed stability or determinism invariants.", file=sys.stderr)
            return 1
        return 0

    patched = run_patched(cfg)
    print(
        f"[INFO] Patched verification ({patched.backend}/{patched.device}): "
        f"Peak Memory: {patched.peak_memory_mb:.2f} MB | NaNs: {patched.nan_count} | Deterministic: {patched.deterministic}"
    )
    return 0 if (patched.nan_count == 0 and patched.deterministic) else 1


if __name__ == "__main__":
    raise SystemExit(main())
