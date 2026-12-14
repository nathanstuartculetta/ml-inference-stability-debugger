"""Verification tests for the PyTorch MiniCausalTransformer stability & memory benchmark."""

import json
import os
import tempfile
import unittest


class TestTransformerBenchmark(unittest.TestCase):
    def test_verified_transformer_benchmark_reproduces_and_fixes_bugs(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed in this environment")

        from debugger.transformer_benchmark import run_verified_benchmark

        with tempfile.TemporaryDirectory() as tmpdir:
            plot_path = os.path.join(tmpdir, "diag.png")
            json_path = os.path.join(tmpdir, "bench.json")
            report = run_verified_benchmark(
                steps=52,
                batch_size=4,
                seq_len=32,
                outlier_step=48,
                seed=42,
                plot_path=plot_path,
                json_path=json_path,
            )

            self.assertTrue(os.path.exists(plot_path), "Expected matplotlib PNG chart to be saved")
            self.assertTrue(os.path.exists(json_path), "Expected JSON metrics file to be saved")
            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)

            self.assertIn(48, loaded["baseline"]["nan_steps"])
            self.assertFalse(loaded["baseline"]["deterministic"])
            self.assertEqual(loaded["patched"]["nan_count"], 0)
            self.assertTrue(loaded["patched"]["deterministic"])
            self.assertGreater(loaded["summary"]["peak_memory_reduction_pct"], 70.0)
            self.assertGreater(loaded["summary"]["single_step_autograd_reduction_pct"], 50.0)
            self.assertEqual(report["patched"]["params"], 863872)

    def test_mini_causal_transformer_output_shape(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed in this environment")

        from debugger.transformer_benchmark import MiniCausalTransformer

        model = MiniCausalTransformer(vocab_size=1024, d_model=128, n_heads=4, n_layers=3).eval()
        idx = torch.randint(0, 1024, (2, 16))
        with torch.inference_mode():
            logits = model(idx, logit_scale=6.0, stable_fp16=True, precision="fp16")
        self.assertEqual(tuple(logits.shape), (2, 16, 1024))
        self.assertTrue(bool(torch.isfinite(logits).all().item()))


if __name__ == "__main__":
    unittest.main()
