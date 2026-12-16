"""CPU-only, generated-data integration tests for the public CV entrypoint."""
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmarks import run_tunnel_5fold_cv as cv


class ToyNet(torch.nn.Module):
    """Minimal surrogate for testing scheduling, calibration and aggregation only."""

    def __init__(self, variant, _cfg):
        super().__init__()
        self.is_whole = variant == "swin_base_whole_vlm"
        self.use_prior = True
        self.use_global_cond = variant == "hetero_cascade_vlm"
        self.proj = torch.nn.Conv2d(3, 1, 1)

    def forward(self, rgb, prior, clahe, global_prob=None, return_aux=False):
        if self.use_global_cond and global_prob is None:
            raise AssertionError("Cascade did not receive fold-specific probabilities.")
        return self.proj(rgb)


class TestTunnelCV(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.args = ["--manifest-dir", str(self.root), "--output-root", str(self.out)]
        with (self.root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id", "source_project", "confirmed_empty",
                             "image_path", "mask_path", "prior_path"])
            for n in range(10):
                writer.writerow([f"toy{n}", "synthetic", int(n == 9),
                                 f"rgb{n}.png", f"mask{n}.png", f"prior{n}.npz"])
        previous = cv.CV_OUT_ROOT, cv.SAM2_CHECKPOINT
        self.addCleanup(setattr, cv, "CV_OUT_ROOT", previous[0])
        self.addCleanup(setattr, cv, "SAM2_CHECKPOINT", previous[1])

    def test_split_and_safeguards(self):
        with redirect_stdout(io.StringIO()):
            splits = cv.main(self.args + ["--split-only"])
            self.assertEqual(splits, cv.main(self.args + ["--split-only"]))
            with self.assertRaisesRegex(ValueError, "Saved splits differ"):
                cv.main(self.args + ["--split-only", "--seed", "17"])
        self.assertEqual(sorted(s for f in splits["folds"] for s in f["test_ids"]),
                         [f"toy{i}" for i in range(10)])
        for spec in splits["folds"]:
            self.assertNotIn("toy9", spec["val_ids"])
            self.assertTrue(spec["val_ids"])
            self.assertFalse(set(spec["test_ids"]) & set(spec["val_ids"] + spec["train_ids"]))
        with (self.root / "manifest.csv").open("a", encoding="utf-8") as f:
            f.write("toy0,synthetic,0,x,y,z\n")
        with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
            cv.main(self.args + ["--split-only"])

    def test_tiny_cv(self):
        for n in range(10):
            rgb = np.full((48, 64, 3), 100 + n, np.uint8)
            mask = np.zeros((48, 64), np.uint8)
            if n != 9:
                mask[8:40, 5 + n:8 + n] = 255
            Image.fromarray(rgb).save(self.root / f"rgb{n}.png")
            Image.fromarray(mask).save(self.root / f"mask{n}.png")
            prior = np.zeros((5, 24, 32), np.float32)
            prior[0, 2:-2, 2:-2] = prior[4, 2:-2, 2:-2] = 1
            np.savez(self.root / f"prior{n}.npz", priors=prior)
        cfg = dict(whole_epochs=1, epochs=1, whole_size=64, canon_max_long=64,
                   crop_size=32, stride=24, samples_per_pos=1, samples_per_neg=1,
                   whole_samples_per_photo=1)
        with (patch.object(cv, "build_cv_model", ToyNet),
              patch.dict(cv.TUNNEL_CFG, cfg),
              patch("torch.cuda.is_available", return_value=False),
              patch.object(cv, "THR_GRID", (.4, .5)), patch.object(cv, "W_GRID", (0., .15)),
              redirect_stdout(io.StringIO())):
            partial = cv.main(self.args + ["--folds", "0"])
            self.assertFalse(partial["leaderboard_val_calibrated"])
            summary = cv.main(self.args + ["--folds", "1", "2", "3", "4"])
            board = summary["leaderboard_val_calibrated"]
            self.assertEqual(board["hetero_cascade_vlm"]["n_oof_images"], 10)
            self.assertEqual(board["swin_base_whole_vlm"]["n_folds_done"], 5)
            self.assertTrue(summary["paired_permutation_10k"])
            pooled = cv.main(["--output-root", str(self.out), "--aggregate-only"])
            self.assertEqual(pooled["leaderboard_val_calibrated"], board)
            p = self.out / "fold2" / "hetero_cascade_vlm" / "per_photo_test_cal.json"
            row = json.loads(p.read_text(encoding="utf-8"))[0]
            p.write_text(json.dumps([row, row]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate IDs"):
                cv.main(self.args + ["--aggregate-only"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
