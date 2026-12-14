"""Regression tests verifying baseline bugs are reproduced and patches resolve them."""

import unittest

from debugger.config import BenchmarkConfig
from debugger.engine import run_baseline, run_patched


class TestMemoryAndStabilityPatches(unittest.TestCase):
    def test_numpy_baseline_reproduces_nan_and_leak_while_patched_fixes_both(self) -> None:
        cfg = BenchmarkConfig(
            batch_size=8,
            seq_len=24,
            hidden_dim=64,
            steps=52,
            outlier_step=48,
            outlier_scale=30.0,
            precision="fp16",
            backend="numpy",
            seed=42,
        )
        baseline = run_baseline(cfg)
        patched = run_patched(cfg)

        self.assertGreaterEqual(baseline.nan_count, 1, "Expected baseline to trigger FP16 NaN at outlier step")
        self.assertIn(48, baseline.nan_steps)
        self.assertFalse(baseline.deterministic, "Expected unseeded baseline to fail determinism check")

        self.assertEqual(patched.nan_count, 0, "Patched run must produce zero NaNs")
        self.assertTrue(patched.deterministic, "Patched run must be deterministic")
        self.assertLess(
            patched.peak_memory_mb,
            baseline.peak_memory_mb * 0.75,
            f"Expected >=25% peak memory reduction (baseline={baseline.peak_memory_mb} MB, patched={patched.peak_memory_mb} MB)",
        )

    def test_torch_backend_if_available(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed in this environment")

        cfg = BenchmarkConfig(
            batch_size=8,
            seq_len=20,
            hidden_dim=64,
            steps=52,
            outlier_step=48,
            outlier_scale=30.0,
            precision="fp16",
            backend="torch",
            seed=42,
        )
        baseline = run_baseline(cfg)
        patched = run_patched(cfg)

        self.assertGreaterEqual(baseline.nan_count, 1)
        self.assertEqual(patched.nan_count, 0)
        self.assertTrue(patched.deterministic)
        self.assertLess(patched.peak_memory_mb, baseline.peak_memory_mb)


if __name__ == "__main__":
    unittest.main()
