"""CPU checks for the Stage II CLI with generated inputs and two tiny test modules."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_stage2_inference as cli


class ToyBranch(torch.nn.Module):
    def __init__(self, variant, *, pretrained, **kwargs):
        super().__init__()
        if pretrained:
            raise AssertionError("Inference should load only local checkpoints.")
        self.is_whole = variant == cli.GLOBAL
        self.use_global_cond = not self.is_whole

    def forward(self, rgb, priors, clahe, global_map=None):
        prob = torch.full_like(rgb[:, :1], 0.75) if self.is_whole else global_map / 2
        return torch.logit(prob)


class InferenceTests(unittest.TestCase):
    def test_probability_and_binary_mask(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "build_stage2_model", ToyBranch):
            root = Path(tmp)
            shape = (96, 240)
            Image.fromarray(np.zeros((*shape, 3), dtype=np.uint8)).save(root / "face.png")
            np.savez(root / "face.npz", priors=np.full((5, *shape), 0.25, np.float16))
            for name, variant in [("global", cli.GLOBAL), ("local", cli.LOCAL)]:
                torch.save({"variant": variant, "model_state": {}}, root / f"{name}.pt")
            with redirect_stdout(io.StringIO()):
                cli.main([
                    "--image", str(root / "face.png"), "--prior-npz", str(root / "face.npz"),
                    "--global-ckpt", str(root / "global.pt"), "--local-ckpt", str(root / "local.pt"),
                    "--output-prefix", str(root / "result"), "--device", "cpu", "--whole-size", "128",
                    "--global-weight", "0.25", "--threshold", "0.46",
                ])
            result = np.load(root / "result_probability.npy", allow_pickle=False)
            self.assertEqual(result.shape, shape)
            self.assertEqual(result.dtype, np.float32)
            expected = (0.25 + 0.75 / 2) * (191 / 255)
            np.testing.assert_allclose(result, expected, atol=1e-6)
            with Image.open(root / "result_mask.png") as mask:
                np.testing.assert_array_equal(np.array(mask), np.full(shape, 255, np.uint8))
            with Image.open(root / "result_probability.png") as preview:
                np.testing.assert_array_equal(np.array(preview), np.rint(result * 255))

    def test_rejects_mismatched_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (160, 96)).save(root / "face.png")
            np.savez(root / "face.npz", priors=np.zeros((5, 160, 96), np.float16))
            with self.assertRaisesRegex(ValueError, "shape"):
                cli.read_photo(root / "face.png", root / "face.npz")
            torch.save({"variant": cli.GLOBAL, "model_state": {}}, root / "global.pt")
            with self.assertRaisesRegex(ValueError, cli.LOCAL):
                cli.load_branch(root / "global.pt", cli.LOCAL, 128, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
