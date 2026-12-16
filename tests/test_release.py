"""Regression checks for paired scores and automatic Stage I prompt selection."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmarks import eval_paired_stats as stats
from src.stage1_macro_prior import cache_whole_priors as cache


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.a, self.b = self.base / "a.json", self.base / "b.json"
        self.a.write_text(json.dumps([{"source_id": "p", "miou": 0.4}, {"source_id": "q", "miou": 0.7}]))
        self.b.write_text(json.dumps([{"source_id": "q", "binary_miou": 0.6}, {"source_id": "p", "binary_miou": 0.3}]))

    def test_paired_cli(self):
        buf = StringIO()
        with redirect_stdout(buf):
            stats.main(["--json-a", str(self.a), "--json-b", str(self.b)])
        result = json.loads(buf.getvalue())
        self.assertEqual(result["metric"], "miou")
        self.assertEqual(result["wins"], 2)
        self.assertAlmostEqual(result["mean_diff"], 0.1)
        self.assertEqual(result, stats.compare_per_photo_json(self.a, self.b, metric="binary_miou"))

    def test_incomplete_or_invalid_pairs(self):
        for keys in [("p", "p"), ("p", "s"), ("p",)]:
            self.b.write_text(json.dumps([{"source_id": key, "miou": 0.5} for key in keys]))
            with self.assertRaises(ValueError):
                stats.compare_per_photo_json(self.a, self.b)
        with self.assertRaises(ValueError):
            stats.paired_bootstrap_and_perm([np.nan], [0.3])

    def test_prior_dispatch_and_stale_cache(self):
        image = self.base / "test.png"
        Image.new("RGB", (8, 6)).save(image)
        manifest = self.base / "inputs.csv"
        manifest.write_text("sample_id,image_path\nface,test.png\n")
        args = ["--input", str(manifest), "--output-dir", str(self.base), "--no-sam2"]
        priors = np.zeros((5, 6, 8), dtype=np.float16)
        with patch.object(cache, "P1Engine") as tunnel, patch.object(cache, "DomainMacroPriorEngine") as other, redirect_stdout(StringIO()):
            tunnel.return_value.predict.return_value = (priors, {}, None)
            other.return_value.predict.return_value = (priors, {})
            cache.main(args)
            cache.main(args)
            tunnel.return_value.predict.assert_called_once()
            other.assert_not_called()
            with np.load(self.base / "face.npz", allow_pickle=False) as data:
                self.assertEqual(json.loads(str(data["metadata"]))["engine"], "tunnel_exact")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                cache.main(args + ["--domain", "geocrack"])
            cache.main(args + ["--domain", "geocrack", "--overwrite"])
            other.return_value.predict.assert_called_once()
            with np.load(self.base / "face.npz", allow_pickle=False) as data:
                self.assertEqual(json.loads(str(data["metadata"]))["engine"], "domain")


if __name__ == "__main__":
    unittest.main()
