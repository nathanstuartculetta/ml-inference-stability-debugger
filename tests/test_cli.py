"""End-to-end CLI smoke tests for `python -m debugger.run`."""

import json
import os
import subprocess
import sys
import tempfile
import unittest


class TestCLIRunner(unittest.TestCase):
    def test_cli_benchmark_executes_and_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "report.json")
            plot_path = os.path.join(tmpdir, "plot.png")
            cmd = [
                sys.executable,
                "-m",
                "debugger.run",
                "--model",
                "synthetic-transformer",
                "--batch-size",
                "8",
                "--steps",
                "52",
                "--precision",
                "fp16",
                "--backend",
                "numpy",
                "--benchmark",
                "--json-out",
                json_path,
                "--plot-out",
                plot_path,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"CLI failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
            self.assertIn("[BENCHMARK] Peak Memory:", proc.stdout)
            self.assertTrue(os.path.exists(json_path), "JSON benchmark output was not created")
            self.assertTrue(os.path.exists(plot_path), "Diagnostic PNG plot was not created")

            with open(json_path, "r", encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["patched"]["nan_count"], 0)
            self.assertTrue(report["patched"]["deterministic"])
            self.assertGreater(report["memory_reduction_pct"], 25.0)


if __name__ == "__main__":
    unittest.main()
