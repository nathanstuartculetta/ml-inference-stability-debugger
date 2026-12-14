"""Diagnostic visualization generator for Baseline vs. Patched inference runs."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import BenchmarkConfig, RunResult


def save_benchmark_plot(
    baseline: RunResult,
    patched: RunResult,
    cfg: BenchmarkConfig,
    output_path: str = "outputs/benchmark_diagnostic.png",
) -> str:
    """Save a clean side-by-side memory curve and summary bar chart."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    reduction_pct = (
        ((baseline.peak_memory_mb - patched.peak_memory_mb) / baseline.peak_memory_mb) * 100.0
        if baseline.peak_memory_mb > 0
        else 0.0
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.8, 1.0]})
    steps = list(range(1, len(baseline.step_memory_mb) + 1))

    ax1.plot(
        steps,
        baseline.step_memory_mb,
        color="#c92a2a",
        linewidth=2.0,
        label=f"Baseline (Unpatched): {baseline.peak_memory_mb:.2f} MB (NaNs: {baseline.nan_count})",
    )
    ax1.plot(
        steps,
        patched.step_memory_mb,
        color="#1c7ed6",
        linewidth=2.0,
        label=f"Patched: {patched.peak_memory_mb:.2f} MB (Stable, -{reduction_pct:.1f}%)",
    )
    ax1.set_title("Memory Allocation Over Inference Steps (MB)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Inference Step")
    ax1.set_ylabel("Tracked Memory (MB)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    labels = ["Peak Memory (MB)", "NaN Steps"]
    base_vals = [baseline.peak_memory_mb, baseline.nan_count]
    patch_vals = [patched.peak_memory_mb, patched.nan_count]
    x = [0, 1]
    width = 0.34

    bars_b = ax2.bar([i - width / 2 for i in x], base_vals, width=width, color="#c92a2a", label="Baseline")
    bars_p = ax2.bar([i + width / 2 for i in x], patch_vals, width=width, color="#1c7ed6", label="Patched")

    max_v = max(base_vals + patch_vals + [1.0])
    for bar in list(bars_b) + list(bars_p):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_v * 0.02,
            f"{h:.2f}" if isinstance(h, float) and h % 1 != 0 else f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_title("Peak Memory & Stability Summary", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"ML Inference Stability Benchmark ({cfg.model_name} | Batch {cfg.batch_size} | {cfg.precision.upper()} | {patched.backend}/{patched.device})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
