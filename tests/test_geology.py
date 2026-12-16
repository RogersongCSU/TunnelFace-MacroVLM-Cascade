"""Synthetic checks for paired geology and per-image aggregation."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stage3_geology.paired_geology import aggregate, axial_error, evaluate_pair
from scripts.evaluate_geology import main, read_mask


class PairedGeologyTests(unittest.TestCase):
    def setUp(self):
        self.gt = np.zeros((10, 10), dtype=bool)
        self.gt[4, 2:7] = True
        self.pred = self.gt.copy()
        self.pred[4, 7:9] = True
        self.manual = np.ones_like(self.gt)
        self.auto = self.manual.copy()
        self.auto[:, 6:] = False

    def test_clipped_edge_lengths_and_denominators(self):
        r = evaluate_pair(self.pred, self.gt, self.auto, self.manual)
        # Four- and six-pixel traces both reduce to three pixels in the smaller region.
        for k, v in zip("ABCD", [4 / 100, 3 / 60, 6 / 100, 3 / 60]):
            self.assertAlmostEqual(r[k], v)
        self.assertAlmostEqual(r["boundary_only_pct"], 25.0)
        self.assertAlmostEqual(r["traces_only_pct"], 50.0)
        self.assertAlmostEqual(r["joint_pct"], 25.0)
        self.assertAlmostEqual(r["fixed_prediction_pct"], 100 / 6)
        self.assertEqual(r["total_error_pct"], 50.0)

    def test_axial_and_distribution_metrics(self):
        self.assertEqual(axial_error(5, 175), 10)
        r = evaluate_pair(self.pred.T, self.gt, self.manual, self.manual)
        self.assertEqual(r["axial_error_deg"], 90.0)
        self.assertEqual(r["orientation_distribution_error"], 1.0)
        self.assertEqual(r["pred_dominant_deg"], 95)
        self.assertEqual(r["gt_dominant_deg"], 5)

    def test_histogram_uses_length(self):
        pred = np.zeros_like(self.gt)
        pred[1, 1:3] = pred[4, 1:3] = True
        pred[1:9, 8] = True
        r = evaluate_pair(pred, self.gt, self.manual, self.manual)
        self.assertEqual(r["pred_dominant_deg"], 95)
        self.assertEqual(r["pred_components"], 3)

    def test_empty_and_invalid_inputs(self):
        empty = np.zeros_like(self.gt)
        r = evaluate_pair(empty, self.gt, self.auto, self.manual)
        self.assertIsNone(r["fixed_prediction_pct"])
        self.assertIsNone(r["axial_error_deg"])
        self.assertEqual(r["joint_pct"], 100.0)
        self.assertEqual(r["orientation_distribution_error"], 1.0)
        r = evaluate_pair(self.pred, self.gt, empty, self.manual)
        self.assertIsNone(r["joint_pct"])
        with self.assertRaises(ValueError):
            evaluate_pair(self.pred, self.gt[:, :-1], self.auto, self.manual)

    def test_seed_averaging_precedes_summary(self):
        rows = []
        for sid, values in enumerate(((1, 3), (1, 9), (2, 4))):
            for seed, err in enumerate(values):
                rows.append(dict(sample_id=str(sid), seed=str(seed), A=1, B=1, C=1, D=1,
                                 axial_error_deg=err))
        _, summary = aggregate(rows)
        self.assertEqual(summary["metrics"]["axial_error_deg"]["median"], 3.0)
        with self.assertRaises(ValueError):
            aggregate(rows + [rows[0]])
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])

    def test_manifest_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, mask in zip(("p", "g", "a", "m"), (self.pred, self.gt, self.auto, self.manual)):
                Image.fromarray(mask.astype(np.uint8) * 255).save(root / (name + ".png"))
            manifest = root / "input.csv"
            manifest.write_text("sample_id,pred_mask,gt_mask,auto_rock,manual_rock\n"
                                "synthetic,p.png,g.png,a.png,m.png\n", encoding="utf-8")
            main(["--manifest", str(manifest), "--output-dir", str(root / "results")])
            summary = json.loads((root / "results/summary.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(summary["metrics"]["joint_pct"]["median"], 25.0)
            self.assertIsNone(summary["correlations"]["D_vs_A"]["pearson"])
            for name in ("per_image", "per_run"):
                with (root / "results" / (name + ".csv")).open(encoding="utf-8") as f:
                    result = list(csv.DictReader(f))
                    self.assertEqual(len(result), 1)
                    self.assertEqual(result[0]["sample_id"], "synthetic")
            Image.fromarray(self.gt.astype(np.uint8) * 128).save(root / "prob.png")
            with self.assertRaises(ValueError):
                read_mask(root / "prob.png")


if __name__ == "__main__":
    unittest.main()
