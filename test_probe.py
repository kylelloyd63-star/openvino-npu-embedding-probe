"""CPU-only checks. No downloaded models or NPU needed."""
import json
import unittest
from pathlib import Path

import numpy as np

import probe


class MetricTests(unittest.TestCase):
    def test_score_before_rounding(self):
        # A projected score barely below the threshold looks like 0.9900.
        exact = np.array([[0.99, (1 - 0.99**2)**0.5]])
        below = np.array([[0.989999, (1 - 0.989999**2)**0.5]])
        ref = np.array([[1.0, 0.0]])
        self.assertLess(probe.cos_rows(below, ref)[0], probe.GATE)
        self.assertEqual(probe.cos_rows(exact, ref)[0], probe.GATE)

    def test_invalid_embeddings(self):
        for x in (0.0, np.nan, np.inf):
            with self.subTest(x=x), self.assertRaises(ValueError):
                probe.pool(np.array([[[x]]]), np.ones((1, 1)))

    def test_rows_preserve_order_and_ignore_padding(self):
        ids = np.arange(1, 7).reshape((3, 2))
        def run(feed):
            return {"hidden": feed["input_ids"][:, :, None]}
        hidden = probe.run_batched(run, ["input_ids"], ids, ids, ids, 2)
        np.testing.assert_array_equal(hidden[:, :, 0], ids)
        np.testing.assert_array_equal(probe.pool(hidden, np.array([[1, 0]]*3)), np.ones((3, 1)))

    def test_hashes_and_inputs(self):
        data = Path(probe.HERE)
        old = json.loads((data / "results/rerun-2026-11-27.json").read_text(encoding="utf-8"))
        self.assertEqual(probe.PINNED_SHA256, old["model_sha256_verified"])
        self.assertEqual(len(json.loads((data / "synthetic_inputs.json").read_text(encoding="utf-8"))["sentences"]), 6)


if __name__ == "__main__":
    unittest.main()
