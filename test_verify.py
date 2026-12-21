import json
import unittest

from verify import ROOT, check_rerun, manifest


def receipt():
    path = ROOT / "results/rerun-2026-11-27.json"
    return json.loads(path.read_text(encoding="utf-8"))["raw_probe_output"]


class EvidenceTests(unittest.TestCase):
    def test_manifest_excludes_itself_and_includes_fixture(self):
        paths = [line.split(b"  ", 1)[1] for line in manifest().splitlines()]
        self.assertNotIn(b"SHA256SUMS.txt", paths)
        self.assertIn(b"synthetic_inputs.json", paths)
        self.assertIn(b"results/rerun-2026-11-27.json", paths)

    def test_reference(self):
        self.assertEqual(check_rerun(receipt()), 9)

    def test_invalid_evidence(self):
        for bad in ({"cos_min": 1}, {"verdict": "PASS"}, {"cos_vs_ref": [float("nan")]*6},
                    {"cos_vs_ref": [0.9877]}, {"tag": "cpu_fp32_b6"}):
            run = receipt()
            run["cells"][2].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_rerun(run)


if __name__ == "__main__":
    unittest.main()
