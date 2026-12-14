"""Frozen whole-image CLIPSeg + SAM 2 Hiera-L macro spatial prior engine.

Self-contained implementation supporting both:
  1. Standard online / cached HuggingFace CLIPSeg (`CIDAS/clipseg-rd64-refined`)
     and installed `sam2` package (`sam2_hiera_large.pt` checkpoint), and
  2. Optional offline local asset directories for air-gapped clusters.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1]
for _sub in (
    _SRC_DIR,
    _SRC_DIR / "stage1_macro_prior",
    _SRC_DIR / "stage2_hetero_cascade",
    _SRC_DIR / "stage3_geology",
    _SRC_DIR / "benchmarks",
):
    if str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

import cv2
import numpy as np
from PIL import Image
from scipy.special import ndtr
import torch
from torch.nn import functional as F
import transformers

if __package__:
    from .p1_geometry import cache_size
    from .p1_prompts import make_prompts
else:
    from p1_geometry import cache_size
    from p1_prompts import make_prompts


SIDE = 352
FILL = (124, 116, 104)
DEFAULT_CLIPSEG_REPO = "CIDAS/clipseg-rd64-refined"
DEFAULT_SAM2_CONFIG = "configs/sam2/sam2_hiera_l.yaml"

PROMPTS = {
    "rock_face": "rough blasted rock wall",
    "arch_lining": "smooth concrete arch ceiling",
    "floor_rubble": "loose crushed stones and gravel pile",
    "machinery": "metal construction machine",
}
CHANNELS = [name + "_t1" for name in PROMPTS] + ["sam2_rock_prior"]

GROUPS: dict[str, dict[str, list[str]]] = {
    "p1_macro": {
        "prompts": list(PROMPTS.values()),
        "channel_names": list(PROMPTS.keys()),
    },
}


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inner_box(width: int, height: int) -> tuple[int, int, int, int]:
    if width < 1 or height < 1:
        raise ValueError("Image width and height must be positive")
    scale = SIDE / max(width, height)
    rw = min(SIDE, max(1, round(width * scale)))
    rh = min(SIDE, max(1, round(height * scale)))
    left, top = (SIDE - rw) // 2, (SIDE - rh) // 2
    return left, top, left + rw, top + rh


def letterbox(image: Image.Image) -> Image.Image:
    left, top, right, bottom = inner_box(*image.size)
    canvas = Image.new("RGB", (SIDE, SIDE), FILL)
    resized = image.convert("RGB").resize((right - left, bottom - top), Image.Resampling.BILINEAR)
    canvas.paste(resized, (left, top))
    return canvas


class FrozenCLIPSeg:
    """Frozen whole-image CLIPSeg wrapper with single-pass vision encoding across 4 macro prompts."""

    def __init__(self, model_source: str | Path | None = None, device: str = "cpu"):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

        src_str, local_only = _resolve_clipseg_source(model_source)
        self.model_source = src_str
        self.device = torch.device(device)
        kwargs = {"local_files_only": True} if local_only else {}
        self.processor = CLIPSegProcessor.from_pretrained(src_str, **kwargs)
        self.model = CLIPSegForImageSegmentation.from_pretrained(src_str, **kwargs)
        self.model.requires_grad_(False).eval().to(self.device)
        self.conditions: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def predict_logits(self, image: Image.Image, prompts: list[str], cache_key: str) -> torch.Tensor:
        image_kwargs = {"do_resize": False}
        if hasattr(self.processor.image_processor, "do_center_crop"):
            image_kwargs["do_center_crop"] = False
        pixels = self.processor(
            images=letterbox(image),
            return_tensors="pt",
            **image_kwargs,
        ).pixel_values.to(self.device)
        if tuple(pixels.shape[-2:]) != (SIDE, SIDE):
            raise ValueError(f"Processor altered required 352x352 field of view: {tuple(pixels.shape[-2:])}")
        if cache_key not in self.conditions:
            tokens = self.processor(text=prompts, padding=True, return_tensors="pt").to(self.device)
            self.conditions[cache_key] = self.model.get_conditional_embeddings(batch_size=len(prompts), **tokens)
        vision = self.model.clip.vision_model(
            pixel_values=pixels,
            output_hidden_states=True,
            return_dict=True,
        )
        n = len(prompts)
        activations = [vision.hidden_states[i + 1].expand(n, -1, -1) for i in self.model.extract_layers]
        logits = self.model.decoder(activations, self.conditions[cache_key], return_dict=True).logits
        return logits.detach().float().cpu()

    def predict(self, image: Image.Image, group: str = "p1_macro") -> np.ndarray:
        if group not in GROUPS:
            raise ValueError(f"Unknown prompt group: {group}")
        logits = self.predict_logits(image, GROUPS[group]["prompts"], cache_key=group)
        return logits.sigmoid().numpy()


def _resolve_clipseg_source(source: str | Path | None) -> tuple[str, bool]:
    if source is None:
        return DEFAULT_CLIPSEG_REPO, os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    p = Path(source)
    if (p / "resources" / "clipseg").is_dir():
        return str((p / "resources" / "clipseg").resolve()), True
    if p.is_dir():
        return str(p.resolve()), True
    return str(source), os.environ.get("HF_HUB_OFFLINE", "0") == "1"


def _load_clip(source: str | Path | None, device: torch.device):
    """Load frozen CLIPSeg and return (helper_module_namespace, engine, spec_dict)."""
    engine = FrozenCLIPSeg(source, device=str(device))
    spec = {
        "model_source": engine.model_source,
        "prompts": PROMPTS,
        "temperature": 1.0,
        "activation": "four-class softmax and sigmoid(rock-max(arch,rubble,machinery)) on native 352x352 logits",
        "restore": "crop 352-square letterbox padding and bilinear interpolate, align_corners=False",
    }
    return sys.modules[__name__], engine, spec


def _load_sam(sam2_source: str | Path | None, device: torch.device, config_name: str = DEFAULT_SAM2_CONFIG):
    """Load frozen SAM 2 Hiera-L from either a checkpoint file or a local SAM 2 asset root."""
    checkpoint: Path | None = None
    if sam2_source is not None:
        p = Path(sam2_source).expanduser().resolve()
        if p.is_file():
            checkpoint = p
        elif p.is_dir():
            cand = p / "checkpoints" / "sam2_hiera_large.pt"
            if cand.is_file():
                checkpoint = cand
            else:
                hits = sorted(p.rglob("sam2*hiera*large*.pt"))
                checkpoint = hits[0] if hits else None
            # Support optional vendored sam2 source folder inside sam2_source
            for sub in sorted(p.glob("sam2-*")):
                if sub.is_dir() and str(sub) not in sys.path:
                    sys.path.insert(0, str(sub))
            runtime_deps = p.parent / "runtime_sam2"
            if runtime_deps.is_dir() and str(runtime_deps) not in sys.path:
                sys.path.insert(0, str(runtime_deps))

    if checkpoint is None or not checkpoint.is_file():
        env_ckpt = os.environ.get("SAM2_CHECKPOINT", "").strip()
        if env_ckpt and Path(env_ckpt).is_file():
            checkpoint = Path(env_ckpt).resolve()
        else:
            raise FileNotFoundError(
                "SAM 2 Hiera-L checkpoint not found. Download `sam2_hiera_large.pt` from Meta SAM 2 "
                "and pass `--sam2-checkpoint /path/to/sam2_hiera_large.pt` or set `SAM2_CHECKPOINT`."
            )

    if device.type == "cpu" and not torch.cuda.is_available():
        import sam2.utils.misc as misc
        misc.get_sdpa_settings = lambda: (True, False, True)

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(config_name, str(checkpoint), device=str(device), mode="eval")
    model.requires_grad_(False)
    predictor = SAM2ImagePredictor(model, mask_threshold=0.0, max_hole_area=0.0, max_sprinkle_area=0.0)
    spec = {
        "enabled": True,
        "config": config_name,
        "checkpoint_name": checkpoint.name,
        "weights_sha256": file_digest(checkpoint),
    }
    return predictor, spec


def _score(logits, quality, variant, index, rock, total_rock):
    mask = logits > 0
    count = int(np.count_nonzero(mask))
    total = mask.size
    area = count / total
    row = {
        "variant": variant,
        "index": index,
        "iou_score": float(quality),
        "area_fraction": area,
        "area_pixels": count,
        "valid": 0 < count < total,
    }
    if not row["valid"]:
        return dict(row, score=None, reason="empty_or_full"), mask
    rock_inside_mass = float(np.sum(rock, where=mask, dtype=np.float64))
    rock_inside = rock_inside_mass / count
    absorbed_nonrock = (count - rock_inside_mass) / (total - total_rock)
    missed_rock = (total_rock - rock_inside_mass) / total_rock
    leak = (absorbed_nonrock + missed_rock) * 0.5
    area_prior = min(1.0, area / 0.15, (1.0 - area) / 0.15)
    score = 0.35 * np.clip(quality, 0, 1) + 0.25 * rock_inside + 0.25 * (1.0 - leak) + 0.15 * area_prior
    return (
        dict(
            row,
            score=float(score),
            rock_inside=rock_inside,
            rock_outside=(total_rock - rock_inside_mass) / (total - count),
            false_inclusion_mass=absorbed_nonrock,
            missed_rock_mass=missed_rock,
            leakage=leak,
            area_prior=area_prior,
        ),
        mask,
    )


def _soften(mask: np.ndarray, sigma_ratio: float = 0.01) -> np.ndarray:
    sigma = max(2.0, float(sigma_ratio) * min(mask.shape))
    foreground = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    background = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    signed = foreground - background
    signed -= np.where(mask, np.float32(0.5), np.float32(-0.5))
    signed /= sigma
    return ndtr(signed, out=signed)


def _restore(activated: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return F.interpolate(activated[None], size=(height, width), mode="bilinear", align_corners=False)[0].numpy()


class P1Engine:
    """Whole-image Stage I Macro Spatial Prior Engine for Tunnel Excavation Faces."""

    def __init__(
        self,
        clipseg_source: str | Path | None = None,
        sam2_source: str | Path | None = None,
        device: str = "cuda",
        only_sam2_off: bool = False,
    ):
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.clip_module, self.clip, clip_spec = _load_clip(clipseg_source, self.device)
        self.sam = None
        sam_spec = {"enabled": False}
        if not only_sam2_off:
            self.sam, sam_spec = _load_sam(sam2_source, self.device)
        code = Path(__file__).resolve().parent
        self.specification = {
            "version": "p1_whole_priors_v1",
            "channel_names": CHANNELS,
            "storage_dtype": "float16",
            "cache_grid": "long edge <=1024; smaller rasters retain native dimensions; unrotated source XY",
            "clipseg": clip_spec,
            "sam2": sam_spec,
            "prompt_grid": "full source raster, independent of the cache grid",
            "score": "0.35*clipped_iou + 0.25*rock_inside + 0.25*(1-leakage) + 0.15*min(1,area/0.15,(1-area)/0.15)",
            "reliability": "w_area=1 when 0.18<=area<=0.85 else 0.25; w_agree=clip((branch_iou-0.30)/0.40); w_conf=clip((best_score-0.45)/0.30); w_sam=w_area*(w_agree+w_conf)/2",
            "softening": "Gaussian CDF of half-pixel-corrected signed EDT; sigma=max(2, 0.01*short_edge)",
            "source_code_sha256": {
                s: file_digest(code / s) for s in ("p1_engine.py", "p1_prompts.py", "p1_geometry.py")
            },
            "versions": {
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                "numpy": np.__version__,
                "opencv": cv2.__version__,
            },
        }
        serialized = json.dumps(
            self.specification, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        )
        self.specification_sha256 = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _native_maps(self, rgb: Image.Image) -> torch.Tensor:
        raw_logits = self.clip.predict_logits(rgb, list(PROMPTS.values()), cache_key="p1_macro")
        if raw_logits.shape != (4, SIDE, SIDE) or not torch.isfinite(raw_logits).all():
            raise ValueError("Unexpected or nonfinite CLIPSeg raw logits")
        x0, y0, x1, y1 = inner_box(*rgb.size)
        logits = raw_logits[:, y0:y1, x0:x1]
        margin = torch.sigmoid(logits[0] - torch.amax(logits[1:], dim=0))
        return torch.cat((torch.softmax(logits, dim=0), margin[None]), dim=0)

    def _candidates(self, rgb: Image.Image, prompts: dict, prob: np.ndarray):
        height, width = prob.shape[1:]
        source_w, source_h = rgb.size
        transform = np.array([width / source_w, height / source_h], dtype=np.float32)
        xy = np.asarray(prompts["point_coords"], dtype=np.float32) * transform
        box = np.asarray(prompts["box"], dtype=np.float32).reshape(2, 2) * transform
        labels = np.asarray(prompts["point_labels"], dtype=np.int32)
        rock = prob[0]
        mass = float(np.sum(rock, dtype=np.float64))
        if not 0 < mass < rock.size:
            raise ValueError("Degenerate full-view rock probability mass")
        results, branch_best, branch_masks = [], {}, {}
        try:
            self.sam.set_image(np.asarray(rgb))
            self.sam._orig_hw = [(height, width)]
            for variant in ("points", "points_box"):
                logits, quality, _ = self.sam.predict(
                    point_coords=xy,
                    point_labels=labels,
                    box=box.reshape(4) if variant == "points_box" else None,
                    return_logits=True,
                    multimask_output=True,
                    normalize_coords=True,
                )
                if (
                    logits.shape != (3, height, width)
                    or quality.shape != (3,)
                    or not np.isfinite(logits).all()
                    or not np.isfinite(quality).all()
                ):
                    raise ValueError(f"Invalid SAM2 candidate output in {variant}")
                for i in range(3):
                    row, mask = _score(logits[i], quality[i], variant, i, rock, mass)
                    results.append(row)
                    if row["valid"] and (variant not in branch_best or row["score"] > branch_best[variant]["score"]):
                        branch_best[variant], branch_masks[variant] = row, mask
        finally:
            self.sam.reset_predictor()
        if not branch_best:
            return results, None, None, None
        winner = max(branch_best.values(), key=lambda item: item["score"])
        agreement = None
        if len(branch_masks) == 2:
            a, b = branch_masks.values()
            agreement = float(np.count_nonzero(a & b) / np.count_nonzero(a | b))
        return results, winner, agreement, branch_masks[winner["variant"]]

    @torch.inference_mode()
    def predict(self, rgb: Image.Image, *, return_qa: bool = False):
        if not isinstance(rgb, Image.Image) or rgb.mode != "RGB":
            raise TypeError("P1Engine expects a PIL RGB Image")
        size = cache_size(*rgb.size)
        native = self._native_maps(rgb)
        cache = _restore(native, size)
        prob, margin = cache[:4], cache[4]
        metadata = {
            "cache_width": size[0],
            "cache_height": size[1],
            "source_width": rgb.width,
            "source_height": rgb.height,
            "channel_names": CHANNELS,
            "w_sam": 0.0,
            "w_area": 0.0,
            "w_conf": 0.0,
            "w_agree": 0.0,
            "area_ratio": None,
            "branch_iou": None,
            "best_score": None,
            "selected_variant": None,
            "selected_index": None,
            "prompts": None,
            "candidates": [],
            "sam_status": "disabled",
        }
        hard, soft = None, None
        blended = margin
        if self.sam is not None:
            source = cache if rgb.size == size else _restore(native, rgb.size)
            prompt = make_prompts(source[4], *source[:4], rgb.size)
            del source
            candidates, winner, iou, hard = self._candidates(rgb, prompt, prob)
            metadata.update(prompts=prompt, candidates=candidates, branch_iou=iou, sam_status="no_valid_candidates")
            if winner is not None:
                area, score = winner["area_fraction"], winner["score"]
                w_area = 1.0 if 0.18 <= area <= 0.85 else 0.25
                w_agree = float(np.clip((iou - 0.3) / 0.4, 0, 1)) if iou is not None else 0.0
                w_conf = float(np.clip((score - 0.45) / 0.3, 0, 1))
                weight = w_area * (0.5 * w_agree + 0.5 * w_conf)
                soft = _soften(hard)
                blended = weight * soft + (1.0 - weight) * margin
                metadata.update(
                    w_sam=weight,
                    w_area=w_area,
                    w_conf=w_conf,
                    w_agree=w_agree,
                    area_ratio=area,
                    best_score=score,
                    selected_variant=winner["variant"],
                    selected_index=winner["index"],
                    sam_status="ok" if iou is not None else "one_valid_branch",
                )
        pooled = np.concatenate((prob, blended[None]))
        if not np.isfinite(pooled).all() or np.min(pooled) < -1e-6 or np.max(pooled) > 1.000001:
            raise ValueError("Nonfinite or out-of-range five-channel prior")
        packed = np.clip(pooled, 0, 1, out=pooled).astype(np.float16)
        qa = {"rock_margin": margin, "sam_soft": soft, "sam_mask": hard} if return_qa else None
        return packed, metadata, qa
