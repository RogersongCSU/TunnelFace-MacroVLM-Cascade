"""Standalone Native-Resolution Stage II Training & Evaluation Pipeline.

Supports:
  - convnext_rgb_tile     : Pure RGB ConvNeXt-Tiny on canonical <=1536 local crops (no VLM prior)
  - convnext_film_whole   : Stage-1 1024x1024 Whole-Face ConvNeXt-Tiny + RGB+CLAHE + 5ch VLM FiLM + Prior Dropout
  - convnext_film_tile    : Stage-2 Dedicated Local <=1536 ConvNeXt-Tiny + RGB+CLAHE + 5ch VLM FiLM + Prior Dropout
  - convnext_film_cascade : Stage-2 Whole-to-Local Cascade (+ 1ch Stage-1 P_global FiLM + Anti-Copy Degradation)
  - resnet34_rgb_tile     : Classic ResNet34 U-Net pure RGB baseline on canonical <=1536 tiles
  - resnet34_film_tile    : Classic ResNet34 U-Net + 5ch VLM FiLM baseline on canonical <=1536 tiles

Strictly reads prepared train/val manifests (zero test leakage during training and calibration
unless explicitly invoked via --eval-test-locked --allow-test-eval on a finished checkpoint).
Evaluates strictly on 100% native-resolution expert masks using exact implementation_v2/stitched_metrics_v2.py.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_SRC_DIR = _Path(__file__).resolve().parents[1]
for _sub in (_SRC_DIR, _SRC_DIR / 'stage1_macro_prior', _SRC_DIR / 'stage2_hetero_cascade', _SRC_DIR / 'stage3_geology', _SRC_DIR / 'benchmarks'):
    if str(_sub) not in _sys.path:
        _sys.path.insert(0, str(_sub))

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import convnext_tiny

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from baselines_v2 import resolve_baseline_weights  # noqa: E402
from cascade_v4 import (  # noqa: E402
    ASPPLite,
    ConvNeXtLocalFiLMNet,
    LocalCascadeDataset,
    apply_tunnel_photometric_aug,
    build_convnext_encoder,
    compute_clahe_luminance,
    extract_convnext_features,
)
from dualscale_v3 import (  # noqa: E402
    FastDualScaleLoss,
    ResidualSpatialFiLM,
    _gaussian_weight_2d,
    canonical_resize_size,
    fast_signed_distance_map,
    letterbox_array,
    seed_all,
    unletterbox_prob,
)
from models_v2 import DoubleConv, build_model as build_v2_model  # noqa: E402
import stitched_metrics_v2 as metrics  # noqa: E402


PROJECT = CODE_DIR.parent
PREPARED_DEFAULT = PROJECT / "outputs/prepared"
SOURCE_DEFAULT: Path | None = None

STAGE2_VARIANTS = (
    "convnext_rgb_tile",
    "convnext_film_whole",
    "swin_base_film_whole",
    "convnext_film_tile",
    "convnext_film_cascade",
    "convnext_film_hetero_cascade",
    "resnet34_rgb_tile",
    "resnet34_film_tile",
)

SWIN_BASE_BACKBONE = "swin_base_patch4_window7_224.ms_in22k_ft_in1k"


# =============================================================================
# Unified Model Wrapper Supporting Whole-Face, Local ConvNeXt, and ResNet34
# =============================================================================
class ConvNeXtWholeCLAHEFiLMNet(nn.Module):
    """Stage-1 1024x1024 Whole-Face Hierarchical Encoder (ConvNeXt-V2 / Swin-Base) + CLAHE + ASPP-Lite + 5ch VLM FiLM."""

    def __init__(
        self,
        weights_path: Path | None,
        use_clahe: bool = True,
        drop_path: float = 0.25,
        use_aspp: bool = True,
        backbone: str = "convnextv2_tiny.fcmae_ft_in22k_in1k",
        img_size: int = 1024,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.use_clahe = use_clahe
        self.use_prior = True
        self.use_global_cond = False
        self.is_whole = True
        self.core = ConvNeXtLocalFiLMNet(
            "convnext_film_tile", weights_path, use_clahe=use_clahe,
            stochastic_depth_prob=drop_path, use_aspp=use_aspp, backbone=backbone, img_size=img_size,
        )

    def forward(self, rgb, prior, clahe=None, p_global=None, return_aux: bool = False):
        return self.core(rgb, prior, clahe, None, return_aux=return_aux)

    def gate_summary(self) -> dict[str, float]:
        return self.core.gate_summary()


class ConvNeXtRGBLocalNet(nn.Module):
    """Pure RGB ConvNeXt / ConvNeXt-V2 local U-Net baseline (matching ASPP-Lite & aux heads for 100% fair comparison)."""

    def __init__(
        self,
        weights_path: Path | None,
        drop_path: float = 0.25,
        use_aspp: bool = True,
        backbone: str = "convnextv2_tiny.fcmae_ft_in22k_in1k",
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.use_clahe = False
        self.use_prior = False
        self.use_global_cond = False
        self.is_whole = False
        self.use_aspp = use_aspp
        self.register_buffer("rgb_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)
        self.encoder, self.is_timm_encoder, self.enc_channels, self.is_nhwc_encoder = build_convnext_encoder(
            backbone=backbone, weights_path=weights_path, use_clahe=False, drop_path=drop_path,
        )
        c1, c2, c3, c4 = self.enc_channels
        self.aspp = ASPPLite(c4, min(256, c4 // 4)) if self.use_aspp else nn.Identity()
        self.dec3 = DoubleConv(c4 + c3, 256)
        self.dec2 = DoubleConv(256 + c2, 128)
        self.dec1 = DoubleConv(128 + c1, 64)
        self.half_res = DoubleConv(64, 32)
        self.full_res = DoubleConv(32 + 3, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.aux_head2 = nn.Conv2d(128, 1, 1)
        self.aux_head1 = nn.Conv2d(64, 1, 1)

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        x = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        f1, f2, f3, f4 = extract_convnext_features(
            self.encoder, self.is_timm_encoder, x,
            is_nhwc=self.is_nhwc_encoder, expected_channels=self.enc_channels,
        )
        d = self.aspp(f4)
        d = self.dec3(torch.cat((F.interpolate(d, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3), dim=1))
        d2 = self.dec2(torch.cat((F.interpolate(d, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2), dim=1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1), dim=1))
        h = self.half_res(F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False))
        f = self.full_res(torch.cat((F.interpolate(h, size=rgb.shape[-2:], mode="bilinear", align_corners=False), rgb), dim=1))
        main_logit = self.head(f)
        if return_aux:
            a2 = F.interpolate(self.aux_head2(d2), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            a1 = F.interpolate(self.aux_head1(d1), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            return main_logit, (a1, a2)
        return main_logit

    def gate_summary(self) -> dict[str, float]:
        if isinstance(self.aspp, ASPPLite):
            return {"aspp_gamma": round(float(self.aspp.gamma.detach().cpu()), 4)}
        return {}


class ResNet34Wrapper(nn.Module):
    """Wraps ResNet34 U-Net into the uniform Stage II model interface."""

    def __init__(self, use_prior: bool, source_root: Path | None = None):
        super().__init__()
        self.use_clahe = False
        self.use_prior = use_prior
        self.use_global_cond = False
        self.is_whole = False
        variant = "multiscale_film_5ch" if use_prior else "rgb"
        res_ckpt = None
        if source_root is not None:
            sr = Path(source_root)
            cands = [
                sr / "resources/resnet34/model.safetensors",
                sr / "resources/pretrained/resnet34/model.safetensors",
            ]
            res_ckpt = next((p for p in cands if p.exists()), None)
            if res_ckpt is None and (sr / 'resources').exists():
                hits = list((sr / 'resources').rglob('*resnet34*.safetensors'))
                res_ckpt = hits[0] if hits else None
        self.net = build_v2_model(variant, encoder_weights=res_ckpt, edge_branch="none")

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        out = self.net(rgb, prior) if self.use_prior else self.net(rgb)
        return (out, ()) if return_aux else out

    def gate_summary(self) -> dict[str, float]:
        out = {}
        for k, m in getattr(self.net, "modulators", {}).items():
            if hasattr(m, "alpha"):
                out[f"alpha_{k}"] = round(float(m.alpha.detach().cpu()), 4)
        return out


def build_stage2_model(
    variant: str,
    source_root: Path,
    use_clahe: bool = True,
    drop_path: float = 0.25,
    use_aspp: bool = True,
    backbone: str = "convnextv2_tiny.fcmae_ft_in22k_in1k",
    whole_size: int = 1024,
) -> nn.Module:
    if variant not in STAGE2_VARIANTS:
        raise ValueError(f"Unsupported variant: {variant}")
    if variant == "resnet34_rgb_tile":
        return ResNet34Wrapper(False, source_root)
    if variant == "resnet34_film_tile":
        return ResNet34Wrapper(True, source_root)
    eff_backbone = SWIN_BASE_BACKBONE if variant == "swin_base_film_whole" else backbone
    weights_path = (
        resolve_baseline_weights("convnext_tiny_unet", source_root)
        if eff_backbone in ("convnext_tiny_in1k", "torchvision_convnext_tiny")
        else None
    )
    if variant == "convnext_rgb_tile":
        return ConvNeXtRGBLocalNet(weights_path, drop_path=drop_path, use_aspp=use_aspp, backbone=eff_backbone)
    if variant in ("convnext_film_whole", "swin_base_film_whole"):
        return ConvNeXtWholeCLAHEFiLMNet(
            weights_path, use_clahe=use_clahe, drop_path=drop_path,
            use_aspp=use_aspp, backbone=eff_backbone, img_size=whole_size,
        )
    m = ConvNeXtLocalFiLMNet(
        variant, weights_path, use_clahe=use_clahe, stochastic_depth_prob=drop_path,
        use_aspp=use_aspp, backbone=eff_backbone,
    )
    m.use_prior = True
    m.is_whole = False
    return m


def build_llrd_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    *,
    encoder_lr_mult: float = 0.25,
    llrd: float = 0.80,
) -> tuple[list[dict], str]:
    """Layer-wise LR decay (LLRD) for ConvNeXt/Swin encoder stages + zero WD on 0D/1D/norm/GRN/pos/gates."""
    enc_top_lr = float(base_lr) * float(encoder_lr_mult)
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    n_decay = n_nodecay = 0

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        norm_name = name[5:] if name.startswith("core.") else name
        low = norm_name.lower()
        no_wd = (
            p.ndim <= 1
            or low.endswith(".bias")
            or any(k in low for k in ("norm", "grn", "alpha", "beta", "gamma", "eta", "relative_position", "pos_embed", "absolute_pos"))
        )
        wd = 0.0 if no_wd else float(weight_decay)
        if no_wd:
            n_nodecay += p.numel()
        else:
            n_decay += p.numel()

        if norm_name.startswith("encoder."):
            sub = norm_name[len("encoder."):]
            if sub.startswith(("stem_", "patch_embed.", "0.")):
                depth = 4
            elif sub.startswith(("stages_0.", "layers_0.", "1.")):
                depth = 3
            elif sub.startswith(("stages_1.", "layers_1.", "2.", "3.")):
                depth = 2
            elif sub.startswith(("stages_2.", "layers_2.", "4.", "5.")):
                depth = 1
            else:
                depth = 0
            lr_i = enc_top_lr * (float(llrd) ** depth)
        elif norm_name.startswith(("net.enc", "net.conv1", "net.bn1", "net.layer")):
            lr_i = enc_top_lr
        else:
            lr_i = float(base_lr)

        key = (round(lr_i, 10), wd)
        buckets.setdefault(key, []).append(p)

    groups = [{"params": ps, "lr": lr_i, "weight_decay": wd} for (lr_i, wd), ps in sorted(buckets.items())]
    lrs = sorted({g["lr"] for g in groups})
    summary = (
        f"groups={len(groups)} | lr_range=[{lrs[0]:.2e}..{lrs[-1]:.2e}] "
        f"| decay={n_decay:,} | no_decay(norm/bias/GRN/pos/gates)={n_nodecay:,}"
    )
    return groups, summary


class ModelEMA:
    """Exponential Moving Average of model weights (ConvNeXt standard small-sample stabilizer)."""

    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                v.copy_(src)


# =============================================================================
# Dataset Loading (Strictly From Prepared Manifests)
# =============================================================================
def load_prepared_split(prepared_dir: Path, split: str, *, allow_test: bool = False) -> list[dict]:
    if split == "test" and not allow_test:
        raise ValueError("Refusing to load 'test' split without explicit --allow-test-eval.")
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split: {split!r}")
    man = prepared_dir / f"manifest_{split}.csv"
    if not man.exists():
        raise FileNotFoundError(f"Missing prepared manifest: {man}. Run prepare_open_benchmarks.py first.")
    photos = []
    with man.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            with Image.open(r["image_path"]) as im:
                try:
                    im.seek(0)
                except EOFError:
                    pass
                rgb = np.array(im.convert("RGB"), copy=True)
            mask = (np.array(Image.open(r["mask_path"]), copy=True) > 0).astype(np.uint8)
            with np.load(r["prior_path"], allow_pickle=False) as z:
                priors = z["priors"].astype(np.float32)  # [5, Hc, Wc]
            photos.append({
                "source_id": r["sample_id"],
                "source_project": r.get("source_project", "未知工程"),
                "orig_w": rgb.shape[1],
                "orig_h": rgb.shape[0],
                "rgb_orig": rgb,
                "mask_orig": mask,
                "priors_orig": priors,
            })
    return photos


class WholeFaceDataset(Dataset):
    """Whole-face 1024x1024 letterbox dataset with CLAHE, Prior Dropout, fast OpenCV affine & SDM."""

    def __init__(self, photos: list[dict], *, samples_per_photo: int = 2, whole_size: int = 1024,
                 prior_dropout_p: float = 0.20, seed: int = 42):
        self.samples_per_photo = samples_per_photo
        self.whole_size = whole_size
        self.prior_dropout_p = prior_dropout_p
        self.seed = seed
        self.epoch = 0
        self.items = []
        for p in photos:
            rgb_g, val_g, _ = letterbox_array(p["rgb_orig"], whole_size, cv2.INTER_AREA, is_mask=False)
            clahe_g = compute_clahe_luminance(rgb_g)
            mask_g, _, _ = letterbox_array(p["mask_orig"].astype(np.float32), whole_size, cv2.INTER_AREA, is_mask=True)
            phi_g = fast_signed_distance_map(mask_g, val_g)
            pri_g = np.stack([letterbox_array(p["priors_orig"][k], whole_size, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0)
            self.items.append({
                "source_id": p["source_id"],
                "rgb_g": rgb_g, "clahe_g": clahe_g, "mask_g": mask_g, "val_g": val_g, "phi_g": phi_g, "pri_g": pri_g,
            })

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_photo

    @staticmethod
    def _flip_rot(t: torch.Tensor, fh: bool, fv: bool, k90: int) -> torch.Tensor:
        if fh:
            t = t.flip(-1)
        if fv:
            t = t.flip(-2)
        if k90:
            t = torch.rot90(t, k90, (-2, -1))
        return t.contiguous()

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx % len(self.items)]
        rng = np.random.default_rng(self.seed * 100003 + self.epoch * 9973 + idx)
        fh = bool(rng.random() < 0.5)
        fv = bool(rng.random() < 0.5)
        k90 = int(rng.integers(4))

        rgb_np, clahe_np = item["rgb_g"], item["clahe_g"]
        mask_np, val_np, phi_np, pri_np = item["mask_g"], item["val_g"], item["phi_g"], item["pri_g"]

        if rng.random() < 0.6:
            sz = rgb_np.shape[0]
            scale = float(rng.uniform(0.88, 1.12))
            angle = float(rng.uniform(-12.0, 12.0))
            tx = float(rng.uniform(-0.04, 0.04)) * sz
            ty = float(rng.uniform(-0.04, 0.04)) * sz
            M = cv2.getRotationMatrix2D((sz * 0.5, sz * 0.5), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            rgb_np = cv2.warpAffine(rgb_np, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            clahe_np = cv2.warpAffine(clahe_np, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask_np = cv2.warpAffine(mask_np, M, (sz, sz), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            val_np = cv2.warpAffine(val_np, M, (sz, sz), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            pri_np = np.stack([
                cv2.warpAffine(pri_np[k], M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                for k in range(5)
            ], axis=0)
            phi_np = fast_signed_distance_map(mask_np, val_np)

        rgb = self._flip_rot(torch.from_numpy(rgb_np).permute(2, 0, 1).float().div_(255.0), fh, fv, k90)
        clahe = self._flip_rot(torch.from_numpy(clahe_np[None]).float(), fh, fv, k90)
        mask = self._flip_rot(torch.from_numpy(mask_np[None]).float(), fh, fv, k90)
        val = self._flip_rot(torch.from_numpy(val_np[None]).float(), fh, fv, k90)
        phi = self._flip_rot(torch.from_numpy(phi_np[None]).float(), fh, fv, k90)
        pri = self._flip_rot(torch.from_numpy(pri_np).float(), fh, fv, k90)

        rgb, clahe = apply_tunnel_photometric_aug(rgb, clahe, rng)
        # Keep letterbox padding bars strictly zero (matching inference-time letterbox)
        rgb = rgb * val
        clahe = clahe * val

        r_pd = rng.random()
        if r_pd < self.prior_dropout_p * 0.5:
            pri = pri.clone()
            pri[4] = pri[4] * float(rng.uniform(0.0, 0.35))
        elif r_pd < self.prior_dropout_p:
            pri = torch.zeros_like(pri)

        return {"rgb": rgb, "clahe": clahe, "mask": mask, "valid": val, "phi": phi, "prior": pri}


# =============================================================================
# Inference, Stage-1 Cache & Exact Native-Resolution Evaluator
# =============================================================================
def precache_eval_views(photos: list[dict], *, canon_max_long: int = 1536, whole_size: int = 1024,
                        global_probs: dict[str, np.ndarray] | None = None) -> None:
    for ph in photos:
        sid = ph["source_id"]
        ow, oh = ph["orig_w"], ph["orig_h"]
        cw, ch = canonical_resize_size(ow, oh, canon_max_long)
        rgb_c = ph["rgb_orig"] if (cw, ch) == (ow, oh) else cv2.resize(ph["rgb_orig"], (cw, ch), interpolation=cv2.INTER_AREA)
        clahe_c = compute_clahe_luminance(rgb_c)
        pri_c = np.stack([cv2.resize(ph["priors_orig"][k], (cw, ch), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)

        rgb_w, _, _ = letterbox_array(ph["rgb_orig"], whole_size, cv2.INTER_AREA, is_mask=False)
        clahe_w = compute_clahe_luminance(rgb_w)
        pri_w = np.stack([letterbox_array(ph["priors_orig"][k], whole_size, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0)

        pg_c, pg_native = None, None
        if global_probs is not None and sid in global_probs:
            pgr = global_probs[sid]
            pg_c = cv2.resize(pgr, (cw, ch), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            pg_native = np.clip(cv2.resize(pgr, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32), 0.0, 1.0)

        ph["_ev"] = {
            "cw": cw, "ch": ch, "rgb_c": rgb_c, "clahe_c": clahe_c, "pri_c": pri_c,
            "rgb_w": rgb_w, "clahe_w": clahe_w, "pri_w": pri_w,
            "pg_c": pg_c, "pg_native": pg_native,
        }


def _tta_ops(use_tta: bool, tta_mode: str = "d4") -> list[tuple[bool, bool, int]]:
    if (not use_tta) or tta_mode == "none":
        return [(False, False, 0)]
    if tta_mode == "flip4":
        return [(False, False, 0), (True, False, 0), (False, True, 0), (True, True, 0)]
    # Full 8-element D4 dihedral group on square inputs (4 flips x {0 deg, 90 deg})
    return [
        (False, False, 0), (True, False, 0), (False, True, 0), (True, True, 0),
        (False, False, 1), (True, False, 1), (False, True, 1), (True, True, 1),
    ]


@torch.inference_mode()
def _predict_local_at_scale(
    model: nn.Module,
    rgb_c: np.ndarray,
    clahe_c: np.ndarray,
    pri_c: np.ndarray,
    pg_c: np.ndarray | None,
    ow: int,
    oh: int,
    device: torch.device,
    *,
    crop_size: int = 512,
    stride: int = 256,
    ops: list[tuple[bool, bool, int]],
    tile_batch_size: int = 8,
) -> np.ndarray:
    ch, cw = rgb_c.shape[:2]
    use_g = bool(getattr(model, "use_global_cond", False))
    cs = min(crop_size, ch, cw)
    ys = list(range(0, max(1, ch - cs + 1), stride))
    if ys[-1] != ch - cs:
        ys.append(ch - cs)
    xs = list(range(0, max(1, cw - cs + 1), stride))
    if xs[-1] != cw - cs:
        xs.append(cw - cs)
    coords = [(y0, x0) for y0 in ys for x0 in xs]

    w2d = _gaussian_weight_2d(cs)
    p_sum = np.zeros((ch, cw), dtype=np.float32)
    w_sum = np.zeros((ch, cw), dtype=np.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for s_idx in range(0, len(coords), tile_batch_size):
            bcoords = coords[s_idx:s_idx + tile_batch_size]
            r_l, cl_l, p_l, pg_l = [], [], [], []
            for y0, x0 in bcoords:
                y1, x1 = y0 + cs, x0 + cs
                rc = rgb_c[y0:y1, x0:x1]
                cc = clahe_c[y0:y1, x0:x1]
                pc = pri_c[:, y0:y1, x0:x1]
                pgc = pg_c[y0:y1, x0:x1] if use_g else None
                if cs != crop_size:
                    rc = cv2.resize(rc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                    cc = cv2.resize(cc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                    pc = np.stack([cv2.resize(pc[k], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
                    if pgc is not None:
                        pgc = cv2.resize(pgc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                r_l.append(torch.from_numpy(rc).permute(2, 0, 1).float().div_(255.0))
                cl_l.append(torch.from_numpy(cc[None]).float())
                p_l.append(torch.from_numpy(pc).float())
                if pgc is not None:
                    pg_l.append(torch.from_numpy(pgc[None]).float())

            rt = torch.stack(r_l, dim=0).to(device)
            clt = torch.stack(cl_l, dim=0).to(device)
            pt = torch.stack(p_l, dim=0).to(device)
            pgt = torch.stack(pg_l, dim=0).to(device) if use_g else None
            p_acc = np.zeros((rt.shape[0], crop_size, crop_size), dtype=np.float32)

            for fh, fv, k90 in ops:
                r_in, c_in, p_in, g_in = rt, clt, pt, pgt
                if fh:
                    r_in, c_in, p_in = r_in.flip(-1), c_in.flip(-1), p_in.flip(-1)
                    if g_in is not None:
                        g_in = g_in.flip(-1)
                if fv:
                    r_in, c_in, p_in = r_in.flip(-2), c_in.flip(-2), p_in.flip(-2)
                    if g_in is not None:
                        g_in = g_in.flip(-2)
                if k90:
                    r_in = torch.rot90(r_in, k90, (-2, -1))
                    c_in = torch.rot90(c_in, k90, (-2, -1))
                    p_in = torch.rot90(p_in, k90, (-2, -1))
                    if g_in is not None:
                        g_in = torch.rot90(g_in, k90, (-2, -1))
                pr = model(r_in, p_in, c_in, g_in).float().sigmoid()
                if k90:
                    pr = torch.rot90(pr, -k90, (-2, -1))
                if fv:
                    pr = pr.flip(-2)
                if fh:
                    pr = pr.flip(-1)
                p_acc += pr[:, 0].cpu().numpy()
            p_acc /= len(ops)

            for bi, (y0, x0) in enumerate(bcoords):
                y1, x1 = y0 + cs, x0 + cs
                ptile = p_acc[bi] if cs == crop_size else cv2.resize(p_acc[bi], (cs, cs), interpolation=cv2.INTER_LINEAR)
                p_sum[y0:y1, x0:x1] += ptile * w2d
                w_sum[y0:y1, x0:x1] += w2d

    canon_p = p_sum / np.maximum(w_sum, 1e-6)
    native = canon_p if (cw, ch) == (ow, oh) else cv2.resize(canon_p, (ow, oh), interpolation=cv2.INTER_LINEAR)
    return np.clip(native, 0.0, 1.0).astype(np.float32)


@torch.inference_mode()
def predict_photo_stage2(
    model: nn.Module,
    photo: dict,
    device: torch.device,
    *,
    whole_size: int = 1024,
    crop_size: int = 512,
    stride: int = 256,
    use_tta: bool = True,
    tta_mode: str = "d4",
    multi_scale: bool = False,
    tile_batch_size: int = 8,
) -> np.ndarray:
    model.eval()
    c = photo["_ev"]
    ow, oh = photo["orig_w"], photo["orig_h"]
    ops = _tta_ops(use_tta, tta_mode)

    if getattr(model, "is_whole", False):
        def _run_whole(sz: int, rgb_w: np.ndarray, cl_w: np.ndarray, pr_w: np.ndarray) -> np.ndarray:
            rt = torch.from_numpy(rgb_w).permute(2, 0, 1).float().div_(255.0)[None].to(device)
            clt = torch.from_numpy(cl_w[None, None]).float().to(device)
            pt = torch.from_numpy(pr_w).float()[None].to(device)
            prob_acc = np.zeros((sz, sz), dtype=np.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for fh, fv, k90 in ops:
                    r_in, c_in, p_in = rt, clt, pt
                    if fh:
                        r_in, c_in, p_in = r_in.flip(-1), c_in.flip(-1), p_in.flip(-1)
                    if fv:
                        r_in, c_in, p_in = r_in.flip(-2), c_in.flip(-2), p_in.flip(-2)
                    if k90:
                        r_in, c_in, p_in = torch.rot90(r_in, k90, (-2, -1)), torch.rot90(c_in, k90, (-2, -1)), torch.rot90(p_in, k90, (-2, -1))
                    pr = model(r_in, p_in, c_in).float().sigmoid()
                    if k90:
                        pr = torch.rot90(pr, -k90, (-2, -1))
                    if fv:
                        pr = pr.flip(-2)
                    if fh:
                        pr = pr.flip(-1)
                    prob_acc += pr[0, 0].cpu().numpy()
            return np.clip(unletterbox_prob(prob_acc / len(ops), ow, oh, sz), 0.0, 1.0).astype(np.float32)

        p1 = _run_whole(whole_size, c["rgb_w"], c["clahe_w"], c["pri_w"])
        if not multi_scale:
            return p1
        sz2 = max(512, int(round(whole_size * 0.75 / 32) * 32))
        rgb_w2, _, _ = letterbox_array(photo["rgb_orig"], sz2, cv2.INTER_AREA, is_mask=False)
        cl_w2 = compute_clahe_luminance(rgb_w2)
        pr_w2 = np.stack([letterbox_array(photo["priors_orig"][k], sz2, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0)
        p2 = _run_whole(sz2, rgb_w2, cl_w2, pr_w2)
        return np.clip(0.70 * p1 + 0.30 * p2, 0.0, 1.0).astype(np.float32)

    p1 = _predict_local_at_scale(
        model, c["rgb_c"], c["clahe_c"], c["pri_c"], c["pg_c"], ow, oh, device,
        crop_size=crop_size, stride=stride, ops=ops, tile_batch_size=tile_batch_size,
    )
    if not multi_scale:
        return p1
    # Multi-scale 0.75x wider-FOV pass to capture wide low-contrast shear zones & long master faults
    cw2, ch2 = max(crop_size, int(round(c["cw"] * 0.75))), max(crop_size, int(round(c["ch"] * 0.75)))
    if cw2 >= c["cw"] - 16 and ch2 >= c["ch"] - 16:
        return p1
    rgb_c2 = cv2.resize(c["rgb_c"], (cw2, ch2), interpolation=cv2.INTER_AREA)
    clahe_c2 = compute_clahe_luminance(rgb_c2)
    pri_c2 = np.stack([cv2.resize(c["pri_c"][k], (cw2, ch2), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
    pg_c2 = cv2.resize(c["pg_c"], (cw2, ch2), interpolation=cv2.INTER_LINEAR).astype(np.float32) if c["pg_c"] is not None else None
    p2 = _predict_local_at_scale(
        model, rgb_c2, clahe_c2, pri_c2, pg_c2, ow, oh, device,
        crop_size=crop_size, stride=stride, ops=ops, tile_batch_size=tile_batch_size,
    )
    return np.clip(0.68 * p1 + 0.32 * p2, 0.0, 1.0).astype(np.float32)


@torch.inference_mode()
def ensure_stage1_cache(
    stage1_ckpt: Path,
    train_photos: list[dict],
    val_photos: list[dict],
    cache_dir: Path,
    device: torch.device,
    *,
    source_root: Path,
    whole_size: int = 1024,
    tta_mode: str = "d4",
    multi_scale: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig = f"{stage1_ckpt.resolve()}:{stage1_ckpt.stat().st_size}:{int(stage1_ckpt.stat().st_mtime)}:{whole_size}:{tta_mode}:ms{int(multi_scale)}"
    sig_p = cache_dir / "stage1_sig.txt"
    need = (not sig_p.exists()) or (sig_p.read_text(encoding="utf-8").strip() != sig)
    if not need:
        for sp, photos in (("train", train_photos), ("val", val_photos)):
            if any(not (cache_dir / sp / f"{ph['source_id']}.png").exists() for ph in photos):
                need = True
                break
    if need:
        print(f"[Stage2] Caching Stage-1 whole-face P_global (TTA={tta_mode}, MS={multi_scale}) from {stage1_ckpt}...", flush=True)
        ckpt = torch.load(stage1_ckpt, map_location="cpu", weights_only=True)
        use_clahe = bool(ckpt.get("use_clahe", True))
        use_aspp = bool(ckpt.get("use_aspp", False))
        s1_variant = str(ckpt.get("variant", "convnext_film_whole"))
        s1_backbone = str(ckpt.get("backbone", SWIN_BASE_BACKBONE if s1_variant == "swin_base_film_whole" else "convnext_tiny_in1k"))
        s1 = build_stage2_model(
            s1_variant, source_root, use_clahe=use_clahe, drop_path=0.0,
            use_aspp=use_aspp, backbone=s1_backbone, whole_size=whole_size,
        ).to(device)
        s1.load_state_dict(ckpt["model_state"])
        s1.eval()
        for sp, photos in (("train", train_photos), ("val", val_photos)):
            precache_eval_views(photos, canon_max_long=1536, whole_size=whole_size)
            sp_dir = cache_dir / sp
            sp_dir.mkdir(parents=True, exist_ok=True)
            for ph in photos:
                prob = predict_photo_stage2(s1, ph, device, whole_size=whole_size, use_tta=True, tta_mode=tta_mode, multi_scale=multi_scale)
                cw, ch = canonical_resize_size(ph["orig_w"], ph["orig_h"], whole_size)
                ps = prob if (cw, ch) == (ph["orig_w"], ph["orig_h"]) else cv2.resize(prob, (cw, ch), interpolation=cv2.INTER_AREA)
                Image.fromarray(np.clip(np.round(ps * 255.0), 0, 255).astype(np.uint8), mode="L").save(sp_dir / f"{ph['source_id']}.png")
        del s1
        if device.type == "cuda":
            torch.cuda.empty_cache()
        sig_p.write_text(sig, encoding="utf-8")

    tr_p, va_p = {}, {}
    for sp, photos, dst in (("train", train_photos, tr_p), ("val", val_photos, va_p)):
        for ph in photos:
            sid = ph["source_id"]
            dst[sid] = np.array(Image.open(cache_dir / sp / f"{sid}.png"), copy=True).astype(np.float32) / 255.0
    return tr_p, va_p


def load_oof_stage1_cache_stage2(
    cache_dir: Path,
    train_photos: list[dict],
    val_photos: list[dict],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load pre-computed leak-free K-Fold OOF Stage-1 probability maps (oof_manifest.json)."""
    man_p = cache_dir / "oof_manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"Missing oof_manifest.json in {cache_dir}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    print(
        f"[Stage2] Loading pre-computed {man.get('n_folds', '?')}-Fold OOF Stage-1 cache from {cache_dir} "
        f"(OOF train mIoU={man.get('oof_train_parity', {}).get('oof_train_miou_pct', '?')}%, "
        f"prob@GT tr={man.get('oof_train_parity', {}).get('oof_train_mean_prob_gt', '?')} "
        f"vs va={man.get('oof_train_parity', {}).get('val_ens_mean_prob_gt', '?')})...",
        flush=True,
    )
    tr_p, va_p = {}, {}
    for sp, photos, dst in (("train", train_photos, tr_p), ("val", val_photos, va_p)):
        for ph in photos:
            sid = ph["source_id"]
            pfile = cache_dir / sp / f"{sid}.png"
            if not pfile.exists():
                raise FileNotFoundError(f"Missing OOF cache map: {pfile}")
            dst[sid] = np.array(Image.open(pfile), copy=True).astype(np.float32) / 255.0
    return tr_p, va_p


def apply_hysteresis_mask(prob: np.ndarray, hi: float, lo: float) -> np.ndarray:
    """Double-threshold hysteresis (connected-component seed-grow): keeps weak pixels connected to strong seeds."""
    weak = (prob >= lo).astype(np.uint8)
    strong = prob >= hi
    if not strong.any():
        return np.zeros_like(strong, dtype=bool)
    _, lbl = cv2.connectedComponents(weak, connectivity=8)
    keep = np.unique(lbl[strong])
    keep = keep[keep > 0]
    if keep.size == 0:
        return np.zeros_like(strong, dtype=bool)
    return np.isin(lbl, keep)


def evaluate_native_stage2(
    prob_by_sid: dict[str, np.ndarray],
    photos: list[dict],
    gt_skels: dict[str, np.ndarray],
    gt_geos: dict[str, dict],
    threshold: float,
    out_dir: Path | None = None,
    *,
    save_previews: bool = False,
    hysteresis_lo: float | None = None,
) -> dict:
    """Exact native-resolution evaluation using implementation_v2/stitched_metrics_v2.py."""
    photo_records = []
    by_proj: dict[str, list[dict]] = {}

    for ph in photos:
        sid = ph["source_id"]
        proj = ph["source_project"]
        gt = ph["mask_orig"] > 0
        valid = np.ones_like(gt, dtype=bool)
        pr = (
            apply_hysteresis_mask(prob_by_sid[sid], hi=threshold, lo=hysteresis_lo)
            if hysteresis_lo is not None
            else (prob_by_sid[sid] >= threshold)
        )

        p5_full = cv2.resize(ph["priors_orig"][4], (ph["orig_w"], ph["orig_h"]), interpolation=cv2.INTER_LINEAR)
        proxy_rock = p5_full >= 0.5

        counts = metrics.pixel_counts(pr, gt, valid)
        pm = metrics.pixel_metrics(counts)
        reg = metrics.region_counts(pr, gt, valid, proxy_rock)

        pred_sk = skeletonize(pr)
        cl_sum, cl_geo = metrics.centerlines_from_skeletons(pred_sk, gt_skels[sid])
        rock_area = int(np.count_nonzero(proxy_rock))
        pred_rock_len = metrics.skeleton_arc_length_in_region(pred_sk, proxy_rock)
        truth_rock_len = metrics.skeleton_arc_length_in_region(gt_skels[sid], proxy_rock)
        gf = metrics.geology_fidelity(
            cl_geo["prediction"], gt_geos[sid], int(valid.size),
            rock_area=rock_area, pred_rock_length_px=pred_rock_len, truth_rock_length_px=truth_rock_len,
        )

        rec = {
            "source_id": sid,
            "source_project": proj,
            "source_width": ph["orig_w"],
            "source_height": ph["orig_h"],
            "counts": counts,
            "pixel_metrics": pm,
            "proxy_regions": reg,
            "centerline": cl_sum,
            "geology_fidelity": gf,
        }
        photo_records.append(rec)
        by_proj.setdefault(proj, []).append(rec)

    def _agg(recs: list[dict]) -> dict:
        def _mean(vals):
            vs = [float(v) for v in vals if v is not None]
            return (sum(vs) / len(vs)) if vs else None

        pixel_macro = {
            k: _mean([r["pixel_metrics"][k] for r in recs])
            for k in ("iou", "dice", "precision", "recall", "binary_miou")
        }
        pooled_counts = {
            k: sum(int(r["counts"][k]) for r in recs)
            for k in ("tp", "fp", "fn", "tn")
        }
        pixel_micro = metrics.pixel_metrics(pooled_counts)
        # Centerline matches (macro & micro)
        matches_out = {}
        for tol in metrics.TOLERANCES:
            ph_sum = sum(r["centerline"]["matches"][tol]["pred_hits"] for r in recs)
            th_sum = sum(r["centerline"]["matches"][tol]["truth_hits"] for r in recs)
            pn_sum = sum(r["centerline"]["matches"][tol]["prediction_pixels"] for r in recs)
            tn_sum = sum(r["centerline"]["matches"][tol]["truth_pixels"] for r in recs)
            matches_out[tol] = {
                "photo_macro": {
                    k: _mean([r["centerline"]["matches"][tol][k] for r in recs])
                    for k in ("precision", "recall", "f1")
                },
                "micro": metrics.match_metrics(ph_sum, th_sum, pn_sum, tn_sum),
            }
        # Proxy regions micro
        proxy_out = {}
        for rk in ("nonrock", "rock"):
            fp = sum(r["proxy_regions"][rk]["fp"] for r in recs)
            tv = sum(r["proxy_regions"][rk]["total_valid"] for r in recs)
            bg = sum(r["proxy_regions"][rk]["background_pixels"] for r in recs)
            proxy_out[rk] = metrics.density_record(fp, tv, bg)

        geo_macro = {
            k: _mean([r["geology_fidelity"][k] for r in recs])
            for k in ("e_geo", "e_p21", "e_p21_rock", "e_ori", "e_len")
        }
        return {
            "photos": len(recs),
            "pixel_macro": pixel_macro,
            "pixel_micro": pixel_micro,
            "centerline": {"matches": matches_out},
            "proxy_regions": proxy_out,
            "geology_fidelity": {"photo_macro": geo_macro},
        }

    summary = {
        "threshold": threshold,
        "hysteresis_lo": hysteresis_lo,
        "overall": _agg(photo_records),
        "by_project": {pj: _agg(rs) for pj, rs in sorted(by_proj.items())},
        "photos": photo_records,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        # Per-photo CSV for easy Excel inspection
        csv_rows = []
        for r in photo_records:
            m05 = r["centerline"]["matches"]["0.5pct_diag"]
            m10 = r["centerline"]["matches"]["1.0pct_diag"]
            csv_rows.append({
                "source_id": r["source_id"],
                "project": r["source_project"],
                "width": r["source_width"],
                "height": r["source_height"],
                "binary_miou": round(float(r["pixel_metrics"]["binary_miou"] or 0.0), 5),
                "iou": round(float(r["pixel_metrics"]["iou"] or 0.0), 5),
                "dice": round(float(r["pixel_metrics"]["dice"] or 0.0), 5),
                "precision": round(float(r["pixel_metrics"]["precision"] or 0.0), 5),
                "recall": round(float(r["pixel_metrics"]["recall"] or 0.0), 5),
                "cl_05pct": round(float(m05["f1"] or 0.0), 5),
                "cl_10pct": round(float(m10["f1"] or 0.0), 5),
                "cl_10pct_P": round(float(m10["precision"] or 0.0), 5),
                "cl_10pct_R": round(float(m10["recall"] or 0.0), 5),
                "nonrock_fp_permille": round(float((r["proxy_regions"]["nonrock"]["fp_per_background_pixel"] or 0.0) * 1000.0), 4),
                "e_geo": round(float(r["geology_fidelity"]["e_geo"] or 0.0), 4),
            })
        with (out_dir / "per_photo_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

        if save_previews:
            _save_visual_board(photos, prob_by_sid, photo_records, threshold, out_dir, hysteresis_lo=hysteresis_lo)
    return summary


def _save_visual_board(
    photos: list[dict],
    prob_by_sid: dict[str, np.ndarray],
    recs: list[dict],
    thr: float,
    out_dir: Path,
    *,
    hysteresis_lo: float | None = None,
) -> None:
    by_sid = {p["source_id"]: p for p in photos}
    ranked = sorted(recs, key=lambda r: float(r["centerline"]["matches"]["1.0pct_diag"]["f1"] or 0.0))

    def render_grid(subset: list[dict], fname: str):
        tiles = []
        tw, th = 560, 420
        for r in subset:
            sid = r["source_id"]
            ph = by_sid[sid]
            im_s = cv2.resize(ph["rgb_orig"], (tw, th), interpolation=cv2.INTER_AREA)
            gt_s = cv2.dilate((cv2.resize(ph["mask_orig"], (tw, th), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            raw_pr = (
                apply_hysteresis_mask(prob_by_sid[sid], hi=thr, lo=hysteresis_lo)
                if hysteresis_lo is not None
                else (prob_by_sid[sid] >= thr)
            )
            pr_s = cv2.dilate((cv2.resize(raw_pr.astype(np.uint8), (tw, th), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ov = (im_s.astype(np.float32) * 0.68).astype(np.uint8)
            ov[gt_s & ~pr_s] = (40, 235, 60)   # Missed GT = Green
            ov[pr_s & ~gt_s] = (245, 50, 50)   # FP = Red
            ov[gt_s & pr_s] = (255, 240, 40)   # TP = Yellow
            cv2.rectangle(ov, (0, 0), (tw, 28), (15, 15, 15), -1)
            f1 = float(r["centerline"]["matches"]["1.0pct_diag"]["f1"] or 0.0)
            iou = float(r["pixel_metrics"]["iou"] or 0.0)
            cv2.putText(ov, f"{sid} | IoU={iou:.3f} CL1.0={f1:.3f} (G=FN R=FP Y=TP)", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(ov)
        if not tiles:
            return
        while len(tiles) % 3 != 0:
            tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
        rows = [np.concatenate(tiles[i:i + 3], axis=1) for i in range(0, len(tiles), 3)]
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / fname)

    render_grid(ranked[:6], "val_preview_worst6.png")
    render_grid(list(reversed(ranked[-6:])), "val_preview_best6.png")


def _f(v, spec: str) -> str:
    return "N/A" if v is None else format(float(v), spec)


def _brief(ev: dict, tag: str) -> str:
    ov = ev["overall"]
    pm = ov["pixel_macro"]
    cl = ov["centerline"]["matches"]
    nr = ov["proxy_regions"]["nonrock"]["fp_per_background_pixel"]
    nr_pm = (nr * 1000.0) if nr is not None else None
    eg = ov["geology_fidelity"]["photo_macro"]["e_geo"]
    bm_pct = (float(pm["binary_miou"]) * 100.0) if pm.get("binary_miou") is not None else None
    return (
        f"[{tag}] mIoU={_f(bm_pct, '.2f')}% FgIoU={_f(pm['iou'], '.4f')} Dice={_f(pm['dice'], '.4f')} "
        f"(P={_f(pm['precision'], '.3f')} R={_f(pm['recall'], '.3f')}) | "
        f"CL0.5={_f(cl['0.5pct_diag']['photo_macro']['f1'], '.4f')} "
        f"CL1.0_Mac={_f(cl['1.0pct_diag']['photo_macro']['f1'], '.4f')} "
        f"CL1.0_Mic={_f(cl['1.0pct_diag']['micro']['f1'], '.4f')} | "
        f"NR_FP={_f(nr_pm, '.3f')}‰ E_geo={_f(eg, '.3f')}"
    )


def quick_val_dual_iou(
    model: nn.Module,
    val_photos: list[dict],
    device: torch.device,
    whole_size: int = 1024,
) -> tuple[float, float, float]:
    fg_ious, bin_mious, dices = [], [], []
    for ph in val_photos:
        prob = predict_photo_stage2(model, ph, device, whole_size=whole_size, stride=320, use_tta=False)
        gt = ph["mask_orig"] > 0
        total_px = int(gt.size)
        pi, pb, pd = [], [], []
        for t in (0.35, 0.45, 0.55):
            pr = prob >= t
            tp = int((pr & gt).sum())
            fp = int((pr & ~gt).sum())
            fn = int((~pr & gt).sum())
            tn = total_px - tp - fp - fn
            u_fg = tp + fp + fn
            u_bg = tn + fp + fn
            fg_i = tp / u_fg if u_fg else 1.0
            bg_i = tn / u_bg if u_bg else 1.0
            pi.append(fg_i)
            pb.append(0.5 * (fg_i + bg_i))
            pd.append(2 * tp / (2 * tp + fp + fn) if u_fg else 1.0)
        fg_ious.append(float(np.mean(pi)))
        bin_mious.append(float(np.mean(pb)))
        dices.append(float(np.mean(pd)))
    return float(np.mean(fg_ious)), float(np.mean(bin_mious)), float(np.mean(dices))


def calibrate_threshold_inram(
    prob_by_sid: dict[str, np.ndarray],
    photos: list[dict],
    gt_skels: dict[str, np.ndarray],
    thresholds: tuple[float, ...] = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
) -> tuple[dict, list[dict]]:
    curve = []
    for thr in thresholds:
        ious, mious, cl05s, cl10s = [], [], [], []
        ph_s = th_s = pn_s = tn_s = 0
        for ph in photos:
            sid = ph["source_id"]
            gt = ph["mask_orig"] > 0
            total_px = int(gt.size)
            pr = prob_by_sid[sid] >= thr
            tp = int((pr & gt).sum())
            fp = int((pr & ~gt).sum())
            fn = int((~pr & gt).sum())
            tn = total_px - tp - fp - fn
            u_fg = tp + fp + fn
            u_bg = tn + fp + fn
            fg_i = tp / u_fg if u_fg else 1.0
            bg_i = tn / u_bg if u_bg else 1.0
            ious.append(fg_i)
            mious.append(0.5 * (fg_i + bg_i))
            cl, _ = metrics.centerlines_from_skeletons(skeletonize(pr), gt_skels[sid])
            m05, m10 = cl["matches"]["0.5pct_diag"], cl["matches"]["1.0pct_diag"]
            cl05s.append(float(m05["f1"] or 0.0))
            cl10s.append(float(m10["f1"] or 0.0))
            ph_s += m10["pred_hits"]
            th_s += m10["truth_hits"]
            pn_s += m10["prediction_pixels"]
            tn_s += m10["truth_pixels"]
        mp = ph_s / max(1, pn_s)
        mr = th_s / max(1, tn_s)
        mf1 = 2 * mp * mr / max(1e-9, mp + mr)
        curve.append({
            "threshold": thr,
            "binary_miou": round(float(np.mean(mious)), 5),
            "macro_iou": round(float(np.mean(ious)), 5),
            "cl_05pct": round(float(np.mean(cl05s)), 5),
            "cl_10pct_macro": round(float(np.mean(cl10s)), 5),
            "cl_10pct_micro": round(float(mf1), 5),
        })
    best = max(curve, key=lambda r: r["macro_iou"] + 0.5 * r["cl_10pct_macro"])
    return best, curve


def calibrate_hysteresis_inram(
    prob_by_sid: dict[str, np.ndarray],
    photos: list[dict],
    gt_skels: dict[str, np.ndarray],
    hi_grid: tuple[float, ...] = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
    lo_grid: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55),
) -> tuple[dict, list[dict]]:
    """Calibrate double-threshold hysteresis (hi > lo) strictly on val."""
    curve = []
    for hi in hi_grid:
        for lo in lo_grid:
            if lo >= hi - 0.04:
                continue
            ious, mious, cl10s = [], [], []
            for ph in photos:
                sid = ph["source_id"]
                gt = ph["mask_orig"] > 0
                total_px = int(gt.size)
                pr = apply_hysteresis_mask(prob_by_sid[sid], hi=hi, lo=lo)
                tp = int((pr & gt).sum())
                fp = int((pr & ~gt).sum())
                fn = int((~pr & gt).sum())
                tn = total_px - tp - fp - fn
                u_fg = tp + fp + fn
                u_bg = tn + fp + fn
                fg_i = tp / u_fg if u_fg else 1.0
                bg_i = tn / u_bg if u_bg else 1.0
                ious.append(fg_i)
                mious.append(0.5 * (fg_i + bg_i))
                cl, _ = metrics.centerlines_from_skeletons(skeletonize(pr), gt_skels[sid])
                cl10s.append(float(cl["matches"]["1.0pct_diag"]["f1"] or 0.0))
            curve.append({
                "hi": hi,
                "lo": lo,
                "binary_miou": round(float(np.mean(mious)), 5),
                "macro_iou": round(float(np.mean(ious)), 5),
                "cl_10pct_macro": round(float(np.mean(cl10s)), 5),
            })
    best = max(curve, key=lambda r: r["macro_iou"] + 0.5 * r["cl_10pct_macro"])
    return best, curve


def run_train_stage2(args: argparse.Namespace) -> dict:
    seed_all(args.seed)
    dev = torch.device(args.device)
    out_root = Path(args.output_dir)
    train_dir = out_root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Stage2] Loading prepared train & val into RAM "
        f"(variant={args.variant}, clahe={not args.no_clahe}, loss={args.loss}, ep={args.epochs}, bs={args.batch_size})...",
        flush=True,
    )
    train_photos = load_prepared_split(args.prepared_dir, "train")
    val_photos = load_prepared_split(args.prepared_dir, "val")
    print(f"[Stage2] Loaded train={len(train_photos)} photos, val={len(val_photos)} photos.", flush=True)

    # Optional Stage-1 global probability cache (supports BOTH pre-built K-Fold OOF cache & single checkpoint!)
    train_pg, val_pg = None, None
    if args.stage1_cache_dir is not None and (Path(args.stage1_cache_dir) / "oof_manifest.json").exists():
        train_pg, val_pg = load_oof_stage1_cache_stage2(Path(args.stage1_cache_dir), train_photos, val_photos)
    elif args.stage1_ckpt is not None and Path(args.stage1_ckpt).exists():
        s1_cache = args.stage1_cache_dir or (out_root.parent / "_stage1_global_cache")
        train_pg, val_pg = ensure_stage1_cache(
            Path(args.stage1_ckpt), train_photos, val_photos, s1_cache, dev,
            source_root=args.source_root, whole_size=args.whole_size, tta_mode=args.tta_mode,
            multi_scale=args.multi_scale_eval,
        )
    elif args.variant in ("convnext_film_cascade", "convnext_film_hetero_cascade"):
        raise FileNotFoundError(
            f"{args.variant} requires either a pre-built OOF --stage1-cache-dir or an existing --stage1-ckpt"
        )

    precache_eval_views(val_photos, canon_max_long=args.canon_max_long, whole_size=args.whole_size, global_probs=val_pg)

    is_whole = args.variant in ("convnext_film_whole", "swin_base_film_whole")
    use_global_cond = args.variant in ("convnext_film_cascade", "convnext_film_hetero_cascade")
    if is_whole:
        ds = WholeFaceDataset(
            train_photos, samples_per_photo=args.samples_per_photo,
            whole_size=args.whole_size, prior_dropout_p=args.prior_dropout, seed=args.seed,
        )
    else:
        ds = LocalCascadeDataset(
            train_photos, train_pg if use_global_cond else None,
            use_global_cond=use_global_cond,
            samples_per_photo=args.samples_per_photo,
            crop_size=512,
            canon_max_long=args.canon_max_long,
            prior_dropout_p=args.prior_dropout,
            global_dropout_p=args.global_dropout,
            seed=args.seed,
        )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(dev.type == "cuda"))

    eff_backbone = SWIN_BASE_BACKBONE if args.variant == "swin_base_film_whole" else args.backbone
    model = build_stage2_model(
        args.variant, args.source_root, use_clahe=(not args.no_clahe),
        drop_path=args.drop_path, use_aspp=(not args.no_aspp), backbone=eff_backbone, whole_size=args.whole_size,
    ).to(dev)
    ema_helper = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_groups, opt_summary = build_llrd_param_groups(
        model, args.lr, args.weight_decay, encoder_lr_mult=args.encoder_lr_mult, llrd=args.llrd,
    )
    print(
        f"[Stage2] Model built: {args.variant} (backbone={eff_backbone}) | trainable params = {n_params:,} "
        f"| aspp={not args.no_aspp} | aux_w={args.aux_weight} | drop_path={args.drop_path} | ema={args.ema_decay}",
        flush=True,
    )
    print(f"[Stage2] Optimizer LLRD: {opt_summary}", flush=True)
    opt = torch.optim.AdamW(param_groups)

    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = math.ceil(len(loader) / grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(total_steps // 8, max(10, steps_per_epoch * 3))

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_scale)
    criterion = FastDualScaleLoss(
        loss=args.loss, pos_weight=args.pos_weight,
        boundary_weight=args.boundary_weight, cldice_weight=args.cldice_weight, skeleton_iterations=12,
    )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    best_iou = -1.0
    best_ep = 0
    history = []
    t_start = time.monotonic()
    updates = 0

    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        ep_loss = 0.0
        n_samples = 0
        opt.zero_grad(set_to_none=True)
        n_batches = len(loader)
        for bi, batch in enumerate(loader, 1):
            rgb = batch["rgb"].to(dev, non_blocking=True)
            clahe = batch["clahe"].to(dev, non_blocking=True)
            mask = batch["mask"].to(dev, non_blocking=True)
            valid = batch["valid"].to(dev, non_blocking=True)
            phi = batch["phi"].to(dev, non_blocking=True)
            pri = batch["prior"].to(dev, non_blocking=True)
            pg = batch["p_global"].to(dev, non_blocking=True) if use_global_cond else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                if args.aux_weight > 0.0:
                    logit, aux_logits = model(rgb, pri, clahe, pg, return_aux=True)
                else:
                    logit, aux_logits = model(rgb, pri, clahe, pg), ()
            loss = criterion(logit.float(), mask.float(), valid.float(), phi.float())
            if aux_logits:
                # Deep auxiliary supervision pushes direct gradient into mid/high FiLM layers (dec1 & dec2)
                w_aux = (args.aux_weight * 0.6, args.aux_weight * 0.4)
                for a_lg, aw in zip(aux_logits, w_aux):
                    loss = loss + aw * criterion(a_lg.float(), mask.float(), valid.float(), phi.float())
            is_step = (bi % grad_accum == 0) or (bi == n_batches)
            denom = grad_accum if (bi <= (n_batches // grad_accum) * grad_accum) else (n_batches % grad_accum)
            (loss / max(1, denom)).backward()
            if is_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if ema_helper is not None:
                    ema_helper.update(model)
                updates += 1
            bs = rgb.shape[0]
            ep_loss += float(loss.detach().item()) * bs
            n_samples += bs

        avg_loss = ep_loss / max(1, n_samples)
        eval_model = ema_helper.ema if (ema_helper is not None and ep >= 3) else model
        val_iou, val_miou, val_dice = quick_val_dual_iou(eval_model, val_photos, dev, whole_size=args.whole_size)
        if val_iou > best_iou:
            best_iou = val_iou
            best_ep = ep
            torch.save({
                "model_state": eval_model.state_dict(),
                "epoch": ep,
                "val_iou": val_iou,
                "val_binary_miou": val_miou,
                "variant": args.variant,
                "backbone": eff_backbone,
                "use_clahe": not args.no_clahe,
                "use_aspp": not args.no_aspp,
                "ema_used": bool(eval_model is not model),
            }, train_dir / "best.pt")

        rec = {
            "epoch": ep,
            "updates": updates,
            "train_loss": avg_loss,
            "val_photo_macro_iou": val_iou,
            "val_photo_binary_miou": val_miou,
            "val_photo_macro_dice": val_dice,
            "best_epoch": best_ep,
            "gates": eval_model.gate_summary(),
        }
        history.append(rec)
        (train_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"epoch {ep}/{args.epochs} | updates {updates} | "
            f"train loss {avg_loss:.5f} | val photo macro IoU {val_iou:.5f} | "
            f"mIoU {val_miou * 100:.2f}% | best epoch {best_ep}",
            flush=True,
        )

    elapsed = time.monotonic() - t_start
    peak_vram = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.type == "cuda" else 0.0
    run_meta = {
        "variant": args.variant,
        "backbone": eff_backbone,
        "use_clahe": not args.no_clahe,
        "use_aspp": not args.no_aspp,
        "aux_weight": args.aux_weight,
        "drop_path": args.drop_path,
        "encoder_lr_mult": args.encoder_lr_mult,
        "llrd": args.llrd,
        "ema_decay": args.ema_decay,
        "tta_mode": args.tta_mode,
        "multi_scale_eval": args.multi_scale_eval,
        "eval_stride": args.eval_stride,
        "loss": args.loss,
        "pos_weight": args.pos_weight,
        "seed": args.seed,
        "train_photos": len(train_photos),
        "val_photos": len(val_photos),
        "epochs_completed": args.epochs,
        "best_epoch": best_ep,
        "best_val_dual_iou_notta": best_iou,
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "trainable_params": n_params,
        "gates_final": (ema_helper.ema if ema_helper is not None else model).gate_summary(),
        "status": "complete",
    }
    (train_dir / "run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Stage2] Training complete in {elapsed:.1f}s ({elapsed / max(1, args.epochs):.2f}s/ep) "
        f"| peak VRAM = {peak_vram:.2f} GB | best_ep = {best_ep} | gates = {run_meta['gates_final']}",
        flush=True,
    )

    # --- Full Native-Resolution Multi-Scale TTA Evaluation on val ---
    print(
        f"[Stage2] Running full 100% native-resolution val evaluation "
        f"(best_ep={best_ep}, TTA={args.tta_mode}, MS={args.multi_scale_eval}, stride={args.eval_stride})...",
        flush=True,
    )
    ckpt = torch.load(train_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prob_val = {
        ph["source_id"]: predict_photo_stage2(
            model, ph, dev, whole_size=args.whole_size, stride=args.eval_stride,
            use_tta=True, tta_mode=args.tta_mode, multi_scale=args.multi_scale_eval,
        )
        for ph in val_photos
    }

    # Save compact uint8 probabilities (lossless PNG) for future ensemble/visualizations (~3 MB total!)
    prob_dir = out_root / "val_probs_u8"
    prob_dir.mkdir(parents=True, exist_ok=True)
    for sid, pr in prob_val.items():
        Image.fromarray(np.clip(np.round(pr * 255.0), 0, 255).astype(np.uint8), mode="L").save(prob_dir / f"{sid}.png")

    # Precompute GT skeletons & geometries once for exact stitched_metrics_v2 evaluation
    gt_skels = {ph["source_id"]: skeletonize(ph["mask_orig"] > 0) for ph in val_photos}
    gt_geos = {sid: metrics.skeleton_geometry(sk) for sid, sk in gt_skels.items()}

    ev_50 = evaluate_native_stage2(prob_val, val_photos, gt_skels, gt_geos, 0.50, out_root / "eval", save_previews=True)
    print("[Stage2] " + _brief(ev_50, "RAW thr=0.50"), flush=True)

    best_thr_rec, curve = calibrate_threshold_inram(prob_val, val_photos, gt_skels)
    cal_thr = float(best_thr_rec["threshold"])
    ev_cal = evaluate_native_stage2(prob_val, val_photos, gt_skels, gt_geos, cal_thr, out_root / "eval_cal", save_previews=False)
    print("[Stage2] " + _brief(ev_cal, f"RAW cal_thr={cal_thr:.2f}"), flush=True)

    cal_summary = {"raw_best_thr": best_thr_rec, "raw_curve": curve}

    # Automatic Decoupled Whole + Local Fusion if Stage-1 whole-face cache is available and this is a local model!
    if (not is_whole) and (val_pg is not None):
        w_g_def = float(args.fusion_global_weight)
        prob_fused_def = {
            ph["source_id"]: np.clip(w_g_def * ph["_ev"]["pg_native"] + (1.0 - w_g_def) * prob_val[ph["source_id"]], 0.0, 1.0).astype(np.float32)
            for ph in val_photos
        }
        ev_f50 = evaluate_native_stage2(prob_fused_def, val_photos, gt_skels, gt_geos, 0.50, out_root / "eval_fused_050", save_previews=False)
        print("[Stage2] " + _brief(ev_f50, f"FUSED(wG={w_g_def:.2f}) thr=0.50"), flush=True)

        # Clean val search over w_g in {0.25, 0.35, 0.45, 0.55} and thr in 0.30..0.70
        best_wg = w_g_def
        best_f_rec = None
        best_f_curve = None
        best_prob_fused = prob_fused_def
        wg_sweep = []
        for wg_cand in (0.15, 0.25, 0.35, 0.45, 0.55):
            pf_c = {
                ph["source_id"]: np.clip(wg_cand * ph["_ev"]["pg_native"] + (1.0 - wg_cand) * prob_val[ph["source_id"]], 0.0, 1.0).astype(np.float32)
                for ph in val_photos
            }
            rec_c, curve_c = calibrate_threshold_inram(pf_c, val_photos, gt_skels)
            score_c = rec_c["macro_iou"] + 0.5 * rec_c["cl_10pct_macro"]
            wg_sweep.append({"w_g": wg_cand, **rec_c})
            if best_f_rec is None or score_c > (best_f_rec["macro_iou"] + 0.5 * best_f_rec["cl_10pct_macro"]):
                best_wg = wg_cand
                best_f_rec = rec_c
                best_f_curve = curve_c
                best_prob_fused = pf_c

        f_thr = float(best_f_rec["threshold"])
        ev_fcal = evaluate_native_stage2(best_prob_fused, val_photos, gt_skels, gt_geos, f_thr, out_root / "eval_fused_cal", save_previews=True)
        print("[Stage2] " + _brief(ev_fcal, f"FUSED(wG={best_wg:.2f}) cal_thr={f_thr:.2f}"), flush=True)
        cal_summary.update({
            "fusion_global_weight_default": w_g_def,
            "fusion_global_weight_best": best_wg,
            "fusion_wg_sweep": wg_sweep,
            "fused_best_thr": best_f_rec,
            "fused_curve": best_f_curve,
        })
        if args.eval_hysteresis:
            best_hyst, hyst_curve = calibrate_hysteresis_inram(best_prob_fused, val_photos, gt_skels)
            ev_fhyst = evaluate_native_stage2(
                best_prob_fused, val_photos, gt_skels, gt_geos,
                float(best_hyst["hi"]), out_root / "eval_fused_hyst",
                save_previews=False, hysteresis_lo=float(best_hyst["lo"]),
            )
            print("[Stage2] " + _brief(ev_fhyst, f"FUSED(wG={best_wg:.2f}) HYST({best_hyst['hi']:.2f}/{best_hyst['lo']:.2f})"), flush=True)
            cal_summary["fused_best_hysteresis"] = best_hyst
            cal_summary["fused_hysteresis_curve"] = hyst_curve

    (out_root / "val_calibration_summary.json").write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")
    return ev_50


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=STAGE2_VARIANTS, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--prepared-dir", type=Path, default=PREPARED_DEFAULT)
    p.add_argument("--source-root", type=Path, default=SOURCE_DEFAULT)
    p.add_argument("--stage1-ckpt", type=Path, default=None)
    p.add_argument("--stage1-cache-dir", type=Path, default=None)
    p.add_argument("--backbone", default="convnextv2_tiny.fcmae_ft_in22k_in1k")
    p.add_argument("--no-clahe", action="store_true")
    p.add_argument("--no-aspp", action="store_true")
    p.add_argument("--aux-weight", type=float, default=0.25)
    p.add_argument("--drop-path", type=float, default=0.25)
    p.add_argument("--encoder-lr-mult", type=float, default=0.25)
    p.add_argument("--llrd", type=float, default=0.80)
    p.add_argument("--ema-decay", type=float, default=0.992)
    p.add_argument("--tta-mode", choices=("none", "flip4", "d4"), default="d4")
    p.add_argument("--multi-scale-eval", action="store_true")
    p.add_argument("--eval-hysteresis", action="store_true")
    p.add_argument("--eval-stride", type=int, default=256)
    p.add_argument("--loss", default="wbce_iou_dice_sdm")
    p.add_argument("--pos-weight", type=float, default=3.0)
    p.add_argument("--boundary-weight", type=float, default=0.15)
    p.add_argument("--cldice-weight", type=float, default=0.20)
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--samples-per-photo", type=int, default=6)
    p.add_argument("--canon-max-long", type=int, default=1536)
    p.add_argument("--whole-size", type=int, default=1024)
    p.add_argument("--prior-dropout", type=float, default=0.15)
    p.add_argument("--global-dropout", type=float, default=0.35)
    p.add_argument("--fusion-global-weight", type=float, default=0.35)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_train_stage2(parse_args())
