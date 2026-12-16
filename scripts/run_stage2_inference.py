"""Run the trained Swin-Base and ConvNeXt-V2 branches on one image and its Stage I prior."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _paths import bootstrap_paths

bootstrap_paths()
from p1_geometry import cache_size
from train_stage2_cascade import (
    SWIN_BASE_BACKBONE,
    build_stage2_model,
    canonical_resize_size,
    precache_eval_views,
    predict_photo_stage2,
)


GLOBAL = "swin_base_film_whole"
LOCAL = "convnext_film_hetero_cascade"
DEFAULT_LOCAL_BACKBONE = "convnextv2_tiny.fcmae_ft_in22k_in1k"


def read_photo(image_path: Path, prior_path: Path) -> dict:
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    with np.load(prior_path, allow_pickle=False) as z:
        prior = z["priors"].astype(np.float32)
        meta = json.loads(str(z["metadata"])) if "metadata" in z else {}
    if (meta.get("source_width", w), meta.get("source_height", h)) != (w, h):
        raise ValueError("Stage I metadata and image dimensions disagree.")
    cw, ch = cache_size(w, h)
    if prior.shape != (5, ch, cw):
        raise ValueError(f"Expected a Stage I prior of shape (5, {ch}, {cw}), got {prior.shape}.")
    if not np.isfinite(prior).all() or prior.min() < 0 or prior.max() > 1:
        raise ValueError("Every Stage I channel must contain finite probabilities in [0, 1].")
    return {
        "source_id": image_path.stem, "orig_w": w, "orig_h": h,
        "rgb_orig": rgb, "priors_orig": prior,
    }


def load_branch(path: Path, variant: str, whole_size: int, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("variant") != variant or "model_state" not in ckpt:
        raise ValueError(f"Expected train_stage2_cascade.py's train/best.pt for {variant}: {path}")
    backbone = SWIN_BASE_BACKBONE if variant == GLOBAL else DEFAULT_LOCAL_BACKBONE
    if ckpt.get("backbone", backbone) != backbone:
        raise ValueError(f"Expected {backbone} in {path}.")
    model = build_stage2_model(
        variant, source_root=None, use_clahe=bool(ckpt.get("use_clahe", True)),
        use_aspp=bool(ckpt.get("use_aspp", True)), drop_path=0.0, backbone=backbone,
        whole_size=whole_size, pretrained=False,
    )
    model.load_state_dict(ckpt["model_state"], strict=True)
    return model.to(device).eval()


def to_u8(prob: np.ndarray) -> np.ndarray:
    if not np.isfinite(prob).all():
        raise ValueError("Non-finite output from model.")
    return np.clip(np.round(prob * 255.0), 0, 255).astype(np.uint8)


@torch.inference_mode()
def infer(photo: dict, args: argparse.Namespace) -> np.ndarray:
    device = torch.device(args.device)
    settings = dict(whole_size=args.whole_size, canon_max_long=args.canon_max_long)
    inference = dict(whole_size=args.whole_size, use_tta=args.tta != "none", tta_mode=args.tta)
    precache_eval_views([photo], **settings)
    model = load_branch(args.global_ckpt, GLOBAL, args.whole_size, device)
    global_prob = predict_photo_stage2(model, photo, device, **inference)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Match the uint8 cache used by ensure_stage1_cache in the training module.
    size = canonical_resize_size(photo["orig_w"], photo["orig_h"], args.whole_size)
    if global_prob.shape[::-1] != size:
        global_prob = cv2.resize(global_prob, size, interpolation=cv2.INTER_AREA)
    cache = to_u8(global_prob).astype(np.float32) / 255.0
    del global_prob
    precache_eval_views([photo], global_probs={photo["source_id"]: cache}, **settings)
    model = load_branch(args.local_ckpt, LOCAL, args.whole_size, device)
    views = photo["_ev"]
    # Keep neighboring tiles contiguous even for an unusually narrow raster.
    stride = min(args.stride, views["ch"], views["cw"])
    local_prob = predict_photo_stage2(
        model, photo, device, crop_size=512, stride=stride,
        tile_batch_size=args.tile_batch_size, **inference,
    )
    w = args.global_weight
    return np.clip(w * views["pg_native"] + (1.0 - w) * local_prob, 0, 1).astype(np.float32)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prior-npz", type=Path, required=True)
    parser.add_argument("--global-ckpt", type=Path, required=True)
    parser.add_argument("--local-ckpt", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--whole-size", type=int, default=1024, help="Global input size used during training.")
    parser.add_argument("--canon-max-long", type=int, default=1536, help="Maximum working side for local tiles.")
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--tile-batch-size", type=int, default=2)
    parser.add_argument("--tta", choices=("none", "flip4", "d4"), default="none")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--global-weight", type=float, default=0.35)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1 or not 0 <= args.global_weight <= 1:
        parser.error("--threshold and --global-weight must be in [0, 1].")
    if args.whole_size < 32 or args.whole_size % 32 or args.canon_max_long < 32:
        parser.error("--whole-size must be a positive multiple of 32 and --canon-max-long at least 32.")
    if not 1 <= args.stride <= 512 or args.tile_batch_size < 1:
        parser.error("Use a stride between 1 and 512 and a positive tile batch size.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Choose --device cpu.")
    paths = [args.image, args.prior_npz, args.global_ckpt, args.local_ckpt]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    prefix = args.output_prefix
    mask, array, preview = [prefix.parent / (prefix.name + suffix) for suffix in
                            ("_mask.png", "_probability.npy", "_probability.png")]
    if any(p.resolve() in {x.resolve() for x in paths} for p in (mask, array, preview)):
        parser.error("Output names overlap an input file. Choose another --output-prefix.")
    photo = read_photo(args.image, args.prior_npz)
    prob = infer(photo, args)
    preview_u8 = to_u8(prob)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(array, prob, allow_pickle=False)
    Image.fromarray(preview_u8).save(preview)
    Image.fromarray((prob >= args.threshold).astype(np.uint8) * 255).save(mask)
    print(f"Mask: {mask}\nFloat32 probabilities: {array}\n8-bit preview: {preview}")


if __name__ == "__main__":
    main()
