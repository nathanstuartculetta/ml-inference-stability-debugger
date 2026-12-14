"""100 deterministic unit verification checks across seeds, shapes, and outlier scales.

Compatible with both `pytest` and `python -m unittest`.
"""

import unittest

import numpy as np

from debugger.patches import set_deterministic_seed, stable_attention_numpy


class TestDeterministicInferenceChecks(unittest.TestCase):
    """Dynamically registers 100 deterministic stability & parity cases."""


def _make_deterministic_case(case_idx: int, seed: int, batch: int, seq_len: int, scale: float):
    def _test(self: unittest.TestCase) -> None:
        head_dim = 16
        shape = (batch, 2, seq_len, head_dim)

        set_deterministic_seed(seed)
        rng1 = np.random.default_rng(seed)
        q1 = (rng1.standard_normal(shape) * scale).astype(np.float16)
        k1 = (rng1.standard_normal(shape) * scale).astype(np.float16)
        v1 = rng1.standard_normal(shape).astype(np.float16)
        out1 = stable_attention_numpy(q1, k1, v1, precision="fp16")

        set_deterministic_seed(seed)
        rng2 = np.random.default_rng(seed)
        q2 = (rng2.standard_normal(shape) * scale).astype(np.float16)
        k2 = (rng2.standard_normal(shape) * scale).astype(np.float16)
        v2 = rng2.standard_normal(shape).astype(np.float16)
        out2 = stable_attention_numpy(q2, k2, v2, precision="fp16")

        self.assertEqual(out1.shape, shape, f"Case {case_idx}: shape mismatch")
        self.assertEqual(out1.dtype, np.float16, f"Case {case_idx}: expected fp16 output")
        self.assertTrue(np.all(np.isfinite(out1)), f"Case {case_idx}: NaN/Inf detected under scale={scale}")
        self.assertTrue(
            np.array_equal(out1, out2),
            f"Case {case_idx}: nondeterministic output detected for seed={seed}",
        )

    _test.__name__ = f"test_deterministic_case_{case_idx:03d}"
    return _test


_idx = 1
for _seed in [7, 13, 21, 42, 64, 99, 128, 256, 512, 1024]:
    for _batch in [2, 4]:
        for _scale in [0.5, 1.0, 5.0, 20.0, 45.0]:
            _seq = 8 if (_idx % 2 == 0) else 12
            setattr(
                TestDeterministicInferenceChecks,
                f"test_deterministic_case_{_idx:03d}",
                _make_deterministic_case(_idx, _seed, _batch, _seq, _scale),
            )
            _idx += 1


if __name__ == "__main__":
    unittest.main()
