"""Decoupled Whole-to-Local Prior-Conditioned ConvNeXt-Tiny FiLM Cascade (v4).

Addresses the exact findings from the v3 dual-scale benchmark & visual autopsy:
  1. Decouples Global (1024x1024 Whole-Face + 5ch VLM FiLM) and Local (<=1536
     canonical 512x512 crops) into TWO dedicated ConvNeXt-Tiny encoders,
     eliminating the shared-encoder scale gradient conflict seen in v3 dual.
  2. Adds a zero-initialized 4th input channel (CLAHE local luminance contrast)
     alongside pretrained RGB so low-contrast wet or blue-cast blasted faces
     expose faint shear bands without perturbing ImageNet stem weights at init.
  3. Supports two clean Stage-2 variants:
       - convnext_film_tile    : Dedicated local ConvNeXt + RGB+CLAHE + 5ch VLM FiLM
                                 + Prior Dropout (zero Stage-1 training dependence).
       - convnext_film_cascade : Dedicated local ConvNeXt + RGB+CLAHE + 5ch VLM FiLM
                                 + 1ch Stage-1 P_global FiLM with strong anti-copy
                                 out-of-sample degradation regularization.
  4. Automatically evaluates BOTH standalone Stage-2 (RAW thr=0.50 via unmodified
     evaluate_stitched_v2.py) AND Decoupled Whole+Local Fusion (via unmodified
     evaluate_stitched_v2.py), plus zero-disk-write in-RAM threshold calibration
     strictly on val(20). Never touches test or quarantine.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_SRC_DIR = _Path(__file__).resolve().parents[1]
for _sub in (_SRC_DIR, _SRC_DIR / 'stage1_macro_prior', _SRC_DIR / 'stage2_hetero_cascade', _SRC_DIR / 'stage3_geology', _SRC_DIR / 'benchmarks'):
    if str(_sub) not in _sys.path:
        _sys.path.insert(0, str(_sub))

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time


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
from dualscale_v3 import (  # noqa: E402
    ConvNeXtDualScaleFiLMNet,
    FastDualScaleLoss,
    PRED_COLUMNS,
    ResidualSpatialFiLM,
    canonical_resize_size,
    export_canonical_val_predictions,
    fast_signed_distance_map,
    load_split_photos,
    precache_val_views,
    predict_whole_photo_prob as predict_v3_whole_prob,
    run_stitched_eval,
    seed_all,
    _gaussian_weight_2d,
)
from models_v2 import DoubleConv  # noqa: E402
import stitched_metrics_v2 as metrics  # noqa: E402


PROJECT = CODE_DIR.parent
SOURCE_DEFAULT: Path | None = None
CACHE_DEFAULT = PROJECT / "outputs/p1_whole_priors/cache"
MASK_DEFAULT = PROJECT / "outputs/returned_trainval"
RECORDS_DEFAULT = MASK_DEFAULT / "records.csv"
DEFAULT_STAGE1_CKPT = PROJECT / "outputs/dualscale_v3_val/convnext_film_whole__wbce_dice_sdm__s42/train/best.pt"

V4_VARIANTS = (
    "convnext_film_tile",            # Dedicated local ConvNeXt-V2 + RGB+CLAHE + 5ch VLM FiLM + Prior Dropout
    "convnext_film_cascade",         # Homogeneous Cascade: ConvNeXt-V2 Global -> ConvNeXt-V2 Local
    "convnext_film_hetero_cascade",  # Heterogeneous Transformer-to-CNN Cascade: Swin-Base Global -> ConvNeXt-V2 Local
)


# =============================================================================
# CLAHE Local Contrast Channel & Dataset Fingerprint
# =============================================================================
def compute_clahe_luminance(rgb_u8: np.ndarray, clip_limit: float = 2.5, grid_size: int = 8) -> np.ndarray:
    """Compute local-contrast-enhanced luminance [H, W] float32 in [0, 1] for low-contrast wet rock faces."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l_enh = clahe.apply(lab[:, :, 0])
    return (l_enh.astype(np.float32) / 255.0)


def compute_mask_fingerprint(mask_root: Path) -> str:
    """Fast deterministic fingerprint over train/val masks so Stage-1 cache auto-refreshes if user edits masks."""
    h = hashlib.sha256()
    for split in ("train", "val"):
        mdir = mask_root / "whole_masks" / split
        if not mdir.exists():
            continue
        for p in sorted(mdir.glob("*.png")):
            st = p.stat()
            h.update(f"{split}/{p.name}:{st.st_size}:{int(st.st_mtime)}|".encode("utf-8"))
    return h.hexdigest()[:16]


# =============================================================================
# Stage-1 Global Probability Cache (Compact uint8 [0..255] -> ~35 MB total!)
# =============================================================================
@torch.inference_mode()
def ensure_stage1_global_probs(
    stage1_ckpt: Path,
    train_photos: list[dict],
    val_photos: list[dict],
    cache_dir: Path,
    device: torch.device,
    *,
    source_root: Path,
    whole_size: int = 1024,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load or generate Stage-1 whole-face probability maps (4x TTA) in compact uint8 format."""
    if not stage1_ckpt.exists():
        raise FileNotFoundError(
            f"Stage-1 whole-face checkpoint not found: {stage1_ckpt}\n"
            "Run PRESET='dualscale_v3_val' (or train convnext_film_whole) first, or pass --stage1-ckpt."
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sig = f"{stage1_ckpt.resolve()}:{stage1_ckpt.stat().st_size}:{int(stage1_ckpt.stat().st_mtime)}:{whole_size}"
    sig_file = cache_dir / "stage1_signature.txt"
    need_gen = (not sig_file.exists()) or (sig_file.read_text(encoding="utf-8").strip() != ckpt_sig)

    all_splits = (("train", train_photos), ("val", val_photos))
    if not need_gen:
        for sp, photos in all_splits:
            for ph in photos:
                if not (cache_dir / sp / f"{ph['source_id']}.png").exists():
                    need_gen = True
                    break

    if need_gen:
        print(f"[v4] Generating Stage-1 whole-face P_global cache from {stage1_ckpt.name} (4x TTA)...", flush=True)
        weights_path = resolve_baseline_weights("convnext_tiny_unet", source_root)
        s1_model = ConvNeXtDualScaleFiLMNet("convnext_film_whole", weights_path).to(device)
        ckpt = torch.load(stage1_ckpt, map_location="cpu", weights_only=True)
        s1_model.load_state_dict(ckpt["model_state"])
        s1_model.eval()

        for sp, photos in all_splits:
            sp_dir = cache_dir / sp
            sp_dir.mkdir(parents=True, exist_ok=True)
            for ph in photos:
                prob_native, _, _ = predict_v3_whole_prob(
                    s1_model, ph, device, whole_size=whole_size, use_tta=True,
                )
                # Store at canonical <=1024 long side as lossless PNG (~0.4 MB each -> ~30 MB total)
                cw, ch = canonical_resize_size(ph["orig_w"], ph["orig_h"], whole_size)
                prob_s = prob_native if (cw, ch) == (ph["orig_w"], ph["orig_h"]) else cv2.resize(
                    prob_native, (cw, ch), interpolation=cv2.INTER_AREA
                )
                u8 = np.clip(np.round(prob_s * 255.0), 0, 255).astype(np.uint8)
                Image.fromarray(u8, mode="L").save(sp_dir / f"{ph['source_id']}.png")

        del s1_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        sig_file.write_text(ckpt_sig, encoding="utf-8")
        print(f"[v4] Stage-1 P_global cache ready at {cache_dir}", flush=True)

    train_p, val_p = {}, {}
    for sp, photos, dst in (("train", train_photos, train_p), ("val", val_photos, val_p)):
        for ph in photos:
            sid = ph["source_id"]
            u8 = np.array(Image.open(cache_dir / sp / f"{sid}.png"), copy=True)
            dst[sid] = u8.astype(np.float32) / 255.0
    return train_p, val_p


def apply_tunnel_photometric_aug(
    rgb_t: torch.Tensor,
    clahe_t: torch.Tensor | None,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Physics-grounded tunnel illumination & blue-LED headlamp randomization with physically consistent CLAHE.

    CRITICAL: CLAHE luminance is recomputed AFTER photometric + radial spotlight augmentation on rgb_aug so
    CLAHE-enabled models cannot shortcut clean precomputed luminance during training and stay 100% consistent
    with test-time inference on dark or blue-LED cast tunnel faces.
    """
    brightness = float(rng.uniform(0.72, 1.28))
    contrast = float(rng.uniform(0.72, 1.28))
    gamma = float(rng.uniform(0.65, 1.45))

    r_cast = rng.random()
    if r_cast < 0.25:
        # Dedicated underground blue-LED headlamp cast (B/R in ~1.20..1.90)
        gains_np = np.array([
            rng.uniform(0.65, 0.85),
            rng.uniform(0.82, 0.96),
            rng.uniform(1.06, 1.32),
        ], dtype=np.float32)
    elif r_cast < 0.50:
        # General color-temperature shift (warm halogen / sodium / neutral cool)
        gains_np = rng.uniform(0.76, 1.22, size=3).astype(np.float32)
    else:
        gains_np = rng.uniform(0.92, 1.08, size=3).astype(np.float32)
    gains = torch.from_numpy(gains_np)[:, None, None]
    sigma = float(rng.uniform(0.0, 0.022))

    m = rgb_t.mean(dim=(-1, -2), keepdim=True)
    out = ((rgb_t - m) * contrast + m).mul(brightness).clamp(0.0, 1.0).pow(gamma)
    out = (out * gains).clamp(0.0, 1.0)

    # 15% luminance-only grayscale conversion so encoder cannot overfit to site rock tint
    if rng.random() < 0.15:
        gray = 0.299 * out[0:1] + 0.587 * out[1:2] + 0.114 * out[2:3]
        out = gray.expand_as(out).clone()

    # 25% radial headlamp spotlight / vignette gradient
    if rng.random() < 0.25:
        _, h, w = out.shape
        cy = float(rng.uniform(0.25, 0.75))
        cx = float(rng.uniform(0.25, 0.75))
        yy = torch.linspace(0.0, 1.0, h, dtype=torch.float32)[:, None]
        xx = torch.linspace(0.0, 1.0, w, dtype=torch.float32)[None, :]
        dist2 = (yy - cy).square() + (xx - cx).square()
        rad2 = float(rng.uniform(0.22, 0.55))
        min_edge = float(rng.uniform(0.35, 0.75))
        vig = min_edge + (1.0 - min_edge) * torch.exp(-dist2 / rad2)
        out = (out * vig[None]).clamp(0.0, 1.0)

    gen = torch.Generator().manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
    rgb_aug = (out + torch.randn(rgb_t.shape, generator=gen) * sigma).clamp(0.0, 1.0)

    # Recompute CLAHE directly from the augmented RGB so train and inference CLAHE are 100% physically identical
    rgb_u8 = (rgb_aug.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    clahe_aug = torch.from_numpy(compute_clahe_luminance(rgb_u8)[None]).float()
    return rgb_aug, clahe_aug


def _expand_conv_3to4_zero_init(old_conv: nn.Conv2d) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        4, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    with torch.no_grad():
        new_conv.weight[:, :3].copy_(old_conv.weight)
        new_conv.weight[:, 3:].zero_()
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv


def build_convnext_encoder(
    backbone: str = "convnextv2_tiny.fcmae_ft_in22k_in1k",
    weights_path: Path | None = None,
    *,
    use_clahe: bool = True,
    drop_path: float = 0.25,
    img_size: int = 1024,
    pretrained: bool = True,
) -> tuple[nn.Module, bool, tuple[int, int, int, int], bool]:
    """Build 4-stage hierarchical encoder (ConvNeXt / ConvNeXt-V2 / Swin-Base).

    Returns (encoder_module, is_timm_features_only, channels_4tuple, is_nhwc_output).
    """
    if backbone in ("convnext_tiny_in1k", "torchvision_convnext_tiny"):
        net = convnext_tiny(weights=None, stochastic_depth_prob=float(drop_path))
        if weights_path is not None:
            net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
        if use_clahe:
            net.features[0][0] = _expand_conv_3to4_zero_init(net.features[0][0])
        return net.features, False, (96, 192, 384, 768), False

    import timm
    is_swin = "swin" in backbone.lower()
    if is_swin:
        enc = timm.create_model(
            backbone,
            pretrained=bool(pretrained),
            features_only=True,
            img_size=int(img_size),
            strict_img_size=False,
            dynamic_img_pad=True,
            drop_path_rate=float(drop_path),
        )
        if use_clahe:
            enc.patch_embed.proj = _expand_conv_3to4_zero_init(enc.patch_embed.proj)
        chs = tuple(int(c) for c in enc.feature_info.channels())
        return enc, True, chs, True

    enc = timm.create_model(backbone, pretrained=bool(pretrained), features_only=True, drop_path_rate=float(drop_path))
    if use_clahe:
        enc.stem_0 = _expand_conv_3to4_zero_init(enc.stem_0)
    chs = tuple(int(c) for c in enc.feature_info.channels())
    return enc, True, chs, False


def extract_convnext_features(
    encoder: nn.Module,
    is_timm: bool,
    x: torch.Tensor,
    is_nhwc: bool = False,
    expected_channels: tuple[int, ...] | None = None,
) -> list[torch.Tensor]:
    if is_timm:
        feats = list(encoder(x))
        if is_nhwc:
            fixed = []
            for idx, f in enumerate(feats):
                exp_c = expected_channels[idx] if expected_channels is not None else None
                if f.ndim == 4 and (exp_c is None or (f.shape[-1] == exp_c and f.shape[1] != exp_c)):
                    f = f.permute(0, 3, 1, 2).contiguous()
                fixed.append(f)
            return fixed
        return feats
    feats = []
    for i, m in enumerate(encoder):
        x = m(x)
        if i % 2 == 1:
            feats.append(x)
    return feats


class ASPPLite(nn.Module):
    """Lightweight depthwise-separable residual ASPP bridge at 1/32 bottleneck (rates 1, 2, 4 + GAP, ~1.19M params)."""

    def __init__(self, channels: int, mid_channels: int = 192):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.SiLU(),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False),
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.SiLU(),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=4, dilation=4, groups=channels, bias=False),
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.SiLU(),
        )
        self.bp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_channels * 4, channels, 1, bias=False),
            nn.GroupNorm(16, channels),
            nn.SiLU(),
        )
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gp = F.interpolate(self.bp(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat((self.b1(x), self.b2(x), self.b3(x), gp), dim=1)
        return x + self.gamma * self.fuse(cat)


# =============================================================================
# Dedicated Local ConvNeXt-Tiny + Zero-Init CLAHE Stem + ASPP-Lite + Multi-Scale FiLM
# =============================================================================
class ConvNeXtLocalFiLMNet(nn.Module):
    """Hierarchical U-Net (ConvNeXt-V2 / ConvNeXt / Swin-Base) with RGB+CLAHE stem, ASPP-Lite, and VLM (+ optional P_global) FiLM."""

    def __init__(
        self,
        variant: str,
        weights_path: Path | None,
        use_clahe: bool = True,
        stochastic_depth_prob: float = 0.25,
        use_aspp: bool = True,
        backbone: str = "convnextv2_tiny.fcmae_ft_in22k_in1k",
        img_size: int = 1024,
    ):
        super().__init__()
        if variant not in V4_VARIANTS:
            raise ValueError(f"Unsupported v4 variant: {variant}")
        self.variant = variant
        self.backbone = backbone
        self.use_clahe = use_clahe
        self.use_aspp = use_aspp
        self.use_global_cond = variant in ("convnext_film_cascade", "convnext_film_hetero_cascade")

        self.register_buffer("rgb_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)

        self.encoder, self.is_timm_encoder, self.enc_channels, self.is_nhwc_encoder = build_convnext_encoder(
            backbone=backbone, weights_path=weights_path, use_clahe=use_clahe,
            drop_path=stochastic_depth_prob, img_size=img_size,
        )
        c1, c2, c3, c4 = self.enc_channels
        self.aspp = ASPPLite(c4, min(256, c4 // 4)) if self.use_aspp else nn.Identity()

        self.dec3 = DoubleConv(c4 + c3, 256)    # 1/16
        self.dec2 = DoubleConv(256 + c2, 128)   # 1/8
        self.dec1 = DoubleConv(128 + c1, 64)    # 1/4
        self.half_res = DoubleConv(64, 32)      # 1/2 (shallow RGB/CLAHE protected)
        in_full = 32 + (4 if self.use_clahe else 3)
        self.full_res = DoubleConv(in_full, 32) # 1/1 + RGB(+CLAHE) skip
        self.head = nn.Conv2d(32, 1, 1)
        # Training-only auxiliary heads to push strong supervision directly into FiLM layers (dec2 & dec1)
        self.aux_head2 = nn.Conv2d(128, 1, 1)
        self.aux_head1 = nn.Conv2d(64, 1, 1)

        # 5ch VLM prior Residual Spatial FiLM at 1/16, 1/8, 1/4
        self.prior_films = nn.ModuleDict({
            name: ResidualSpatialFiLM(5, ch) for name, ch in (("dec3", 256), ("dec2", 128), ("dec1", 64))
        })
        # Optional 1ch Stage-1 P_global Residual Spatial FiLM at 1/16, 1/8, 1/4
        self.global_films = nn.ModuleDict()
        if self.use_global_cond:
            for name, ch in (("dec3", 256), ("dec2", 128), ("dec1", 64)):
                self.global_films[name] = ResidualSpatialFiLM(1, ch)

    def _build_input(self, rgb: torch.Tensor, clahe: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_norm = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        if self.use_clahe:
            assert clahe is not None
            c_norm = (clahe - 0.5) / 0.25
            enc_in = torch.cat((rgb_norm, c_norm), dim=1)
            skip_in = torch.cat((rgb, clahe), dim=1)
            return enc_in, skip_in
        return rgb_norm, rgb

    def forward(
        self,
        rgb: torch.Tensor,
        prior: torch.Tensor,
        clahe: torch.Tensor | None = None,
        p_global: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        enc_in, skip_in = self._build_input(rgb, clahe)
        f1, f2, f3, f4 = extract_convnext_features(
            self.encoder, self.is_timm_encoder, enc_in,
            is_nhwc=self.is_nhwc_encoder, expected_channels=self.enc_channels,
        )

        d = self.aspp(f4)
        aux_feats: dict[str, torch.Tensor] = {}
        for name, dec, skip in (("dec3", self.dec3, f3), ("dec2", self.dec2, f2), ("dec1", self.dec1, f1)):
            d = dec(torch.cat((F.interpolate(d, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), dim=1))
            d = self.prior_films[name](d, prior)
            if self.use_global_cond and p_global is not None:
                d = self.global_films[name](d, p_global)
            if return_aux and name in ("dec2", "dec1"):
                aux_feats[name] = d

        h_res = self.half_res(F.interpolate(d, scale_factor=2.0, mode="bilinear", align_corners=False))
        f_res = self.full_res(torch.cat((F.interpolate(h_res, size=rgb.shape[-2:], mode="bilinear", align_corners=False), skip_in), dim=1))
        main_logit = self.head(f_res)
        if return_aux:
            a2 = F.interpolate(self.aux_head2(aux_feats["dec2"]), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            a1 = F.interpolate(self.aux_head1(aux_feats["dec1"]), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            return main_logit, (a1, a2)
        return main_logit

    def gate_summary(self) -> dict[str, float]:
        out = {f"alpha_{k}": round(float(m.alpha.detach().cpu()), 4) for k, m in self.prior_films.items()}
        for k, m in self.global_films.items():
            out[f"beta_{k}"] = round(float(m.alpha.detach().cpu()), 4)
        if isinstance(self.aspp, ASPPLite):
            out["aspp_gamma"] = round(float(self.aspp.gamma.detach().cpu()), 4)
        return out


# =============================================================================
# Local Multi-Scale Dataset with CLAHE, Prior Dropout & Anti-Copy P_global Sim
# =============================================================================
class LocalCascadeDataset(Dataset):
    """Photo-balanced in-RAM local crop dataset (<=canon_max_long) with CLAHE + Prior/Global regularization."""

    def __init__(
        self,
        photos: list[dict],
        global_probs: dict[str, np.ndarray] | None,
        *,
        use_global_cond: bool,
        samples_per_photo: int = 6,
        crop_size: int = 512,
        canon_max_long: int = 1536,
        prior_dropout_p: float = 0.20,
        global_dropout_p: float = 0.30,
        seed: int = 42,
    ):
        self.use_global_cond = use_global_cond
        self.samples_per_photo = samples_per_photo
        self.crop_size = crop_size
        self.prior_dropout_p = prior_dropout_p
        self.global_dropout_p = global_dropout_p
        self.seed = seed
        self.epoch = 0

        self.items = []
        for p in photos:
            sid = p["source_id"]
            rgb_o, mask_o, pri_o = p["rgb_orig"], p["mask_orig"], p["priors_orig"]
            cw, ch = canonical_resize_size(p["orig_w"], p["orig_h"], canon_max_long)
            if (cw, ch) == (p["orig_w"], p["orig_h"]):
                rgb_c = rgb_o
                mask_c = mask_o.astype(np.float32)
            else:
                rgb_c = cv2.resize(rgb_o, (cw, ch), interpolation=cv2.INTER_AREA)
                mask_c = (cv2.resize(mask_o.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA) > 0.15).astype(np.float32)
            clahe_c = compute_clahe_luminance(rgb_c)
            pri_c = np.stack([cv2.resize(pri_o[k], (cw, ch), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)

            pg_c = None
            if use_global_cond and global_probs is not None:
                pg_raw = global_probs[sid]
                pg_c = cv2.resize(pg_raw, (cw, ch), interpolation=cv2.INTER_LINEAR).astype(np.float32)

            ys, xs = np.where(mask_c > 0.5)
            if len(ys) > 8000:
                step = max(1, len(ys) // 8000)
                ys, xs = ys[::step], xs[::step]

            self.items.append({
                "source_id": sid,
                "cw": cw,
                "ch": ch,
                "rgb_c": rgb_c,
                "clahe_c": clahe_c,
                "mask_c": mask_c,
                "pri_c": pri_c,
                "pg_c": pg_c,
                "pos_ys": ys,
                "pos_xs": xs,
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

    def _degrade_global_prob(self, pg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Simulate realistic out-of-sample Stage-1 P_global imperfections so Stage 2 never copies train P_global."""
        if rng.random() < self.global_dropout_p:
            return np.zeros_like(pg, dtype=np.float32)
        out = pg.copy()
        h, w = out.shape
        # 1. Mild spatial shift misalignment (+-10 px)
        dx = int(rng.integers(-10, 11))
        dy = int(rng.integers(-10, 11))
        if dx != 0 or dy != 0:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # 2. Blur & probability calibration drift
        if rng.random() < 0.7:
            k = int(rng.choice([3, 5, 7]))
            out = cv2.GaussianBlur(out, (k, k), 0)
        gamma = float(rng.uniform(0.65, 1.75))
        scale = float(rng.uniform(0.55, 1.05))
        out = np.clip(np.power(np.clip(out, 0.0, 1.0), gamma) * scale, 0.0, 1.0)
        # 3. Random rectangular false-negative cutouts (teaches Stage 2 to recover missed faults)
        n_cut = int(rng.integers(1, 4))
        for _ in range(n_cut):
            ch_b = int(rng.integers(48, 160))
            cw_b = int(rng.integers(48, 160))
            cy0 = int(rng.integers(0, max(1, h - ch_b)))
            cx0 = int(rng.integers(0, max(1, w - cw_b)))
            out[cy0:cy0 + ch_b, cx0:cx0 + cw_b] *= float(rng.uniform(0.0, 0.2))
        # 4. Synthetic false-positive blobs/streaks (teaches Stage 2 to verify P_global against local RGB+CLAHE)
        if rng.random() < 0.50:
            fp_canvas = np.zeros((h, w), dtype=np.float32)
            n_fp = int(rng.integers(1, 4))
            for _ in range(n_fp):
                x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
                ang = float(rng.uniform(0.0, math.pi))
                length = float(rng.uniform(24.0, 110.0))
                x2 = int(np.clip(x1 + math.cos(ang) * length, 0, w - 1))
                y2 = int(np.clip(y1 + math.sin(ang) * length, 0, h - 1))
                thick = int(rng.integers(3, 11))
                val_fp = float(rng.uniform(0.35, 0.85))
                cv2.line(fp_canvas, (x1, y1), (x2, y2), val_fp, thickness=thick, lineType=cv2.LINE_AA)
            fp_canvas = cv2.GaussianBlur(fp_canvas, (9, 9), 0)
            out = np.maximum(out, fp_canvas)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx % len(self.items)]
        rng = np.random.default_rng(self.seed * 100003 + self.epoch * 9973 + idx)
        ch, cw = item["ch"], item["cw"]
        cs = self.crop_size

        # Wider multi-scale zoom [0.75, 1.25] for stronger scale robustness
        zoom = float(rng.uniform(0.75, 1.25)) if rng.random() < 0.75 else 1.0
        box_s = max(160, min(min(ch, cw), int(round(cs / zoom))))

        if len(item["pos_ys"]) > 0 and rng.random() < 0.70:
            p_idx = int(rng.integers(len(item["pos_ys"])))
            cy = int(item["pos_ys"][p_idx]) + int(rng.integers(-box_s // 3, box_s // 3 + 1))
            cx = int(item["pos_xs"][p_idx]) + int(rng.integers(-box_s // 3, box_s // 3 + 1))
            y0 = max(0, min(ch - box_s, cy - box_s // 2))
            x0 = max(0, min(cw - box_s, cx - box_s // 2))
        else:
            y0 = int(rng.integers(0, max(1, ch - box_s + 1)))
            x0 = int(rng.integers(0, max(1, cw - box_s + 1)))
        y1, x1 = y0 + box_s, x0 + box_s

        rgb_crop = item["rgb_c"][y0:y1, x0:x1]
        clahe_crop = item["clahe_c"][y0:y1, x0:x1]
        mask_crop = item["mask_c"][y0:y1, x0:x1]
        pri_crop = item["pri_c"][:, y0:y1, x0:x1]
        pg_crop = item["pg_c"][y0:y1, x0:x1] if self.use_global_cond else None

        if box_s != cs:
            rgb_crop = cv2.resize(rgb_crop, (cs, cs), interpolation=cv2.INTER_LINEAR)
            clahe_crop = cv2.resize(clahe_crop, (cs, cs), interpolation=cv2.INTER_LINEAR)
            mask_crop = (cv2.resize(mask_crop, (cs, cs), interpolation=cv2.INTER_AREA) > 0.15).astype(np.float32)
            pri_crop = np.stack([cv2.resize(pri_crop[k], (cs, cs), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
            if pg_crop is not None:
                pg_crop = cv2.resize(pg_crop, (cs, cs), interpolation=cv2.INTER_LINEAR)

        phi_crop = fast_signed_distance_map(mask_crop, np.ones((cs, cs), dtype=np.float32))

        fh = bool(rng.random() < 0.5)
        fv = bool(rng.random() < 0.5)
        k90 = int(rng.integers(4))

        rgb_t = self._flip_rot(torch.from_numpy(rgb_crop).permute(2, 0, 1).float().div_(255.0), fh, fv, k90)
        clahe_t = self._flip_rot(torch.from_numpy(clahe_crop[None]).float(), fh, fv, k90)
        mask_t = self._flip_rot(torch.from_numpy(mask_crop[None]).float(), fh, fv, k90)
        valid_t = torch.ones((1, cs, cs), dtype=torch.float32)
        phi_t = self._flip_rot(torch.from_numpy(phi_crop[None]).float(), fh, fv, k90)
        pri_t = self._flip_rot(torch.from_numpy(pri_crop).float(), fh, fv, k90)

        # Physics-grounded tunnel illumination & blue-headlamp domain randomization
        rgb_t, clahe_t = apply_tunnel_photometric_aug(rgb_t, clahe_t, rng)

        # Stochastic Prior Modality Dropout (prevents prior-fallback collapse)
        r_pd = rng.random()
        if r_pd < self.prior_dropout_p * 0.5:
            pri_t = pri_t.clone()
            pri_t[4] = pri_t[4] * float(rng.uniform(0.0, 0.35))
        elif r_pd < self.prior_dropout_p:
            pri_t = torch.zeros_like(pri_t)

        sample = {
            "rgb": rgb_t,
            "clahe": clahe_t,
            "mask": mask_t,
            "valid": valid_t,
            "phi": phi_t,
            "prior": pri_t,
        }
        if self.use_global_cond and pg_crop is not None:
            pg_deg = self._degrade_global_prob(pg_crop, rng)
            sample["p_global"] = self._flip_rot(torch.from_numpy(pg_deg[None]).float(), fh, fv, k90)
        return sample


# =============================================================================
# Fast Batched Sliding-Window Inference + In-RAM Val Calibration & Fusion
# =============================================================================
def precache_v4_val(val_photos: list[dict], val_global_probs: dict[str, np.ndarray], canon_max_long: int) -> None:
    for ph in val_photos:
        sid = ph["source_id"]
        orig_w, orig_h = ph["orig_w"], ph["orig_h"]
        cw, ch = canonical_resize_size(orig_w, orig_h, canon_max_long)
        rgb_c = ph["rgb_orig"] if (cw, ch) == (orig_w, orig_h) else cv2.resize(ph["rgb_orig"], (cw, ch), interpolation=cv2.INTER_AREA)
        clahe_c = compute_clahe_luminance(rgb_c)
        pri_c = np.stack([cv2.resize(ph["priors_orig"][k], (cw, ch), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
        pg_raw = val_global_probs[sid]
        pg_c = cv2.resize(pg_raw, (cw, ch), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        pg_native = cv2.resize(pg_raw, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        ph["_v4"] = {
            "cw": cw, "ch": ch,
            "rgb_c": rgb_c, "clahe_c": clahe_c, "pri_c": pri_c,
            "pg_c": pg_c, "pg_native": np.clip(pg_native, 0.0, 1.0),
        }


@torch.inference_mode()
def predict_v4_photo(
    model: ConvNeXtLocalFiLMNet,
    photo: dict,
    device: torch.device,
    *,
    crop_size: int = 512,
    stride: int = 320,
    use_tta: bool = True,
    tile_batch_size: int = 8,
) -> np.ndarray:
    model.eval()
    c = photo["_v4"]
    cw, ch = c["cw"], c["ch"]
    rgb_c, clahe_c, pri_c, pg_c = c["rgb_c"], c["clahe_c"], c["pri_c"], c["pg_c"]
    orig_w, orig_h = photo["orig_w"], photo["orig_h"]

    cs = min(crop_size, ch, cw)
    ys = list(range(0, max(1, ch - cs + 1), stride))
    if ys[-1] != ch - cs:
        ys.append(ch - cs)
    xs = list(range(0, max(1, cw - cs + 1), stride))
    if xs[-1] != cw - cs:
        xs.append(cw - cs)
    coords = [(y0, x0) for y0 in ys for x0 in xs]

    weight_2d = _gaussian_weight_2d(cs)
    prob_sum = np.zeros((ch, cw), dtype=np.float32)
    w_sum = np.zeros((ch, cw), dtype=np.float32)
    flips = [(False, False), (True, False), (False, True), (True, True)] if use_tta else [(False, False)]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for s_idx in range(0, len(coords), tile_batch_size):
            batch_coords = coords[s_idx:s_idx + tile_batch_size]
            r_list, cl_list, p_list, pg_list = [], [], [], []
            for y0, x0 in batch_coords:
                y1, x1 = y0 + cs, x0 + cs
                rc = rgb_c[y0:y1, x0:x1]
                cc = clahe_c[y0:y1, x0:x1]
                pc = pri_c[:, y0:y1, x0:x1]
                pgc = pg_c[y0:y1, x0:x1] if model.use_global_cond else None
                if cs != crop_size:
                    rc = cv2.resize(rc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                    cc = cv2.resize(cc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                    pc = np.stack([cv2.resize(pc[k], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
                    if pgc is not None:
                        pgc = cv2.resize(pgc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                r_list.append(torch.from_numpy(rc).permute(2, 0, 1).float().div_(255.0))
                cl_list.append(torch.from_numpy(cc[None]).float())
                p_list.append(torch.from_numpy(pc).float())
                if pgc is not None:
                    pg_list.append(torch.from_numpy(pgc[None]).float())

            rt = torch.stack(r_list, dim=0).to(device)
            clt = torch.stack(cl_list, dim=0).to(device)
            pt = torch.stack(p_list, dim=0).to(device)
            pgt = torch.stack(pg_list, dim=0).to(device) if model.use_global_cond else None

            p_acc = np.zeros((rt.shape[0], crop_size, crop_size), dtype=np.float32)
            for fh, fv in flips:
                r_in, c_in, p_in, g_in = rt, clt, pt, pgt
                if fh:
                    r_in, c_in, p_in = r_in.flip(-1), c_in.flip(-1), p_in.flip(-1)
                    if g_in is not None:
                        g_in = g_in.flip(-1)
                if fv:
                    r_in, c_in, p_in = r_in.flip(-2), c_in.flip(-2), p_in.flip(-2)
                    if g_in is not None:
                        g_in = g_in.flip(-2)
                lg = model(r_in, p_in, c_in, g_in)
                pr = lg.float().sigmoid()
                if fv:
                    pr = pr.flip(-2)
                if fh:
                    pr = pr.flip(-1)
                p_acc += pr[:, 0].cpu().numpy()
            p_acc /= len(flips)

            for bi, (y0, x0) in enumerate(batch_coords):
                y1, x1 = y0 + cs, x0 + cs
                p_tile = p_acc[bi] if cs == crop_size else cv2.resize(p_acc[bi], (cs, cs), interpolation=cv2.INTER_LINEAR)
                prob_sum[y0:y1, x0:x1] += p_tile * weight_2d
                w_sum[y0:y1, x0:x1] += weight_2d

    canon_prob = prob_sum / np.maximum(w_sum, 1e-6)
    native = canon_prob if (cw, ch) == (orig_w, orig_h) else cv2.resize(canon_prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(native, 0.0, 1.0).astype(np.float32)


def quick_v4_val_iou(model: ConvNeXtLocalFiLMNet, val_photos: list[dict], device: torch.device, threshold: float = 0.5) -> tuple[float, float]:
    """Dual-threshold (0.35 & 0.50) average native IoU for smooth checkpoint selection (zero extra forward pass)."""
    ious, dices = [], []
    thrs = (0.35, threshold) if abs(threshold - 0.35) > 1e-4 else (threshold,)
    for ph in val_photos:
        prob = predict_v4_photo(model, ph, device, use_tta=False)
        gt = ph["mask_orig"] > 0
        ph_ious, ph_dices = [], []
        for t in thrs:
            pred = prob >= t
            tp = int((pred & gt).sum())
            fp = int((pred & ~gt).sum())
            fn = int((~pred & gt).sum())
            u = tp + fp + fn
            ph_ious.append(tp / u if u else 1.0)
            ph_dices.append(2 * tp / (2 * tp + fp + fn) if u else 1.0)
        ious.append(float(np.mean(ph_ious)))
        dices.append(float(np.mean(ph_dices)))
    return float(np.mean(ious)), float(np.mean(dices))


def inram_calibrate_threshold(
    prob_by_sid: dict[str, np.ndarray],
    val_photos: list[dict],
    gt_skels: dict[str, np.ndarray],
    thresholds: tuple[float, ...] = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
) -> tuple[dict, list[dict]]:
    """Zero-disk-write exact native-res val calibration for IoU & CL_1.0% Macro/Micro."""
    curve = []
    for thr in thresholds:
        ious, cl05s, cl10s = [], [], []
        ph_all = th_all = pn_all = tn_all = 0
        for ph in val_photos:
            sid = ph["source_id"]
            gt = ph["mask_orig"] > 0
            pr = prob_by_sid[sid] >= thr
            tp = int((pr & gt).sum())
            fp = int((pr & ~gt).sum())
            fn = int((~pr & gt).sum())
            u = tp + fp + fn
            ious.append(tp / u if u else 1.0)
            cl, _ = metrics.centerlines_from_skeletons(skeletonize(pr), gt_skels[sid])
            m05 = cl["matches"]["0.5pct_diag"]
            m10 = cl["matches"]["1.0pct_diag"]
            cl05s.append(float(m05["f1"] or 0.0))
            cl10s.append(float(m10["f1"] or 0.0))
            ph_all += m10["pred_hits"]
            th_all += m10["truth_hits"]
            pn_all += m10["prediction_pixels"]
            tn_all += m10["truth_pixels"]
        mp = ph_all / max(1, pn_all)
        mr = th_all / max(1, tn_all)
        mf1 = 2 * mp * mr / max(1e-9, mp + mr)
        curve.append({
            "threshold": thr,
            "macro_iou": round(float(np.mean(ious)), 5),
            "cl_05pct": round(float(np.mean(cl05s)), 5),
            "cl_10pct_macro": round(float(np.mean(cl10s)), 5),
            "cl_10pct_micro": round(float(mf1), 5),
        })
    # Pick balanced best threshold by (macro_iou + 0.5 * cl_10pct_macro)
    best = max(curve, key=lambda r: r["macro_iou"] + 0.5 * r["cl_10pct_macro"])
    return best, curve


# =============================================================================
# Main Train + Official Stitched Eval + Automatic Decoupled Fusion Pipeline
# =============================================================================
def _f(v, spec: str) -> str:
    return "N/A" if v is None else format(float(v), spec)


def _brief(ev: dict, tag: str) -> str:
    ov = ev["overall"]
    pm = ov["pixel_macro"]
    cl = ov["centerline"]["matches"]
    nr = ov["proxy_regions"]["nonrock"]["fp_per_background_pixel"]
    nr_pm = (nr * 1000.0) if nr is not None else None
    eg = ov["geology_fidelity"]["photo_macro"]["e_geo"]
    return (
        f"[{tag}] MacIoU={_f(pm['iou'], '.4f')} Dice={_f(pm['dice'], '.4f')} "
        f"(P={_f(pm['precision'], '.3f')} R={_f(pm['recall'], '.3f')}) | "
        f"CL0.5={_f(cl['0.5pct_diag']['photo_macro']['f1'], '.4f')} "
        f"CL1.0_Mac={_f(cl['1.0pct_diag']['photo_macro']['f1'], '.4f')} "
        f"CL1.0_Mic={_f(cl['1.0pct_diag']['micro']['f1'], '.4f')} | "
        f"NR_FP={_f(nr_pm, '.3f')}‰ E_geo={_f(eg, '.3f')}"
    )


def run_v4_experiment(args: argparse.Namespace) -> dict:
    seed_all(args.seed)
    dev = torch.device(args.device)
    out_root = Path(args.output_dir)
    train_dir = out_root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[v4] Loading train(58) & val(20) into RAM "
        f"(variant={args.variant}, clahe={not args.no_clahe}, loss={args.loss}, ep={args.epochs}, bs={args.batch_size})...",
        flush=True,
    )
    train_photos = load_split_photos(args.records, args.source_root, args.mask_root, args.cache_root, "train")
    val_photos = load_split_photos(args.records, args.source_root, args.mask_root, args.cache_root, "val")

    stage1_cache = args.stage1_cache_dir or (out_root.parent / "_stage1_global_cache")
    train_pg, val_pg = ensure_stage1_global_probs(
        args.stage1_ckpt, train_photos, val_photos, stage1_cache, dev,
        source_root=args.source_root, whole_size=args.whole_size,
    )
    precache_v4_val(val_photos, val_pg, args.canon_max_long)

    use_global_cond = (args.variant == "convnext_film_cascade")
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

    weights_path = resolve_baseline_weights("convnext_tiny_unet", args.source_root)
    model = ConvNeXtLocalFiLMNet(args.variant, weights_path, use_clahe=(not args.no_clahe)).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[v4] Model built: {args.variant} | trainable params = {n_params:,} | weights = {weights_path.name}", flush=True)

    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (enc_params if name.startswith("encoder.") else dec_params).append(p)
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr * 0.5},
        {"params": dec_params, "lr": args.lr},
    ], weight_decay=args.weight_decay)

    total_steps = args.epochs * len(loader)
    warmup_steps = min(total_steps // 10, max(10, len(loader) * 2))

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_scale)
    criterion = FastDualScaleLoss(
        loss=args.loss,
        pos_weight=args.pos_weight,
        boundary_weight=args.boundary_weight,
        cldice_weight=args.cldice_weight,
        skeleton_iterations=12,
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
        for batch in loader:
            rgb = batch["rgb"].to(dev, non_blocking=True)
            clahe = batch["clahe"].to(dev, non_blocking=True)
            mask = batch["mask"].to(dev, non_blocking=True)
            valid = batch["valid"].to(dev, non_blocking=True)
            phi = batch["phi"].to(dev, non_blocking=True)
            pri = batch["prior"].to(dev, non_blocking=True)
            pg = batch["p_global"].to(dev, non_blocking=True) if use_global_cond else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                logit = model(rgb, pri, clahe, pg)
            loss = criterion(logit.float(), mask.float(), valid.float(), phi.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            updates += 1
            bs = rgb.shape[0]
            ep_loss += float(loss.detach().item()) * bs
            n_samples += bs

        avg_loss = ep_loss / max(1, n_samples)
        val_iou, val_dice = quick_v4_val_iou(model, val_photos, dev, threshold=args.threshold)
        if val_iou > best_iou:
            best_iou = val_iou
            best_ep = ep
            torch.save({
                "model_state": model.state_dict(),
                "epoch": ep,
                "val_iou": val_iou,
                "variant": args.variant,
                "use_clahe": not args.no_clahe,
            }, train_dir / "best.pt")

        rec = {
            "epoch": ep,
            "updates": updates,
            "train_loss": avg_loss,
            "val_photo_macro_iou": val_iou,
            "val_photo_macro_dice": val_dice,
            "best_epoch": best_ep,
            "gates": model.gate_summary(),
        }
        history.append(rec)
        (train_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        # Exact line format parsed by run_experiments_pycharm.py
        print(
            f"epoch {ep}/{args.epochs} | updates {updates} | "
            f"train loss {avg_loss:.5f} | val photo macro IoU {val_iou:.5f} | best epoch {best_ep}",
            flush=True,
        )

    elapsed = time.monotonic() - t_start
    peak_vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.type == "cuda" else 0.0
    run_meta = {
        "variant": args.variant,
        "use_clahe": not args.no_clahe,
        "loss": args.loss,
        "seed": args.seed,
        "epochs_completed": args.epochs,
        "best_epoch": best_ep,
        "best_val_photo_macro_iou_notta": best_iou,
        "elapsed_seconds": elapsed,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "trainable_params": n_params,
        "gates_final": model.gate_summary(),
        "stage1_ckpt": str(args.stage1_ckpt),
        "mask_fingerprint": compute_mask_fingerprint(args.mask_root),
        "status": "complete",
    }
    (train_dir / "run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[v4] Training complete in {elapsed:.1f}s ({elapsed / max(1, args.epochs):.2f}s/ep) "
        f"| peak VRAM = {peak_vram_gb:.2f} GB | best_ep = {best_ep} | gates = {run_meta['gates_final']}",
        flush=True,
    )

    # --- Full Native-Resolution 4x TTA Evaluation ---
    print(f"[v4] Running full native-resolution val prediction (best_ep={best_ep}, 4x TTA)...", flush=True)
    ckpt = torch.load(train_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prob_local = {ph["source_id"]: predict_v4_photo(model, ph, dev, use_tta=True) for ph in val_photos}

    # 1. Official standalone Stage-2 eval @ args.threshold (0.50) via UNMODIFIED evaluate_stitched_v2.py
    pred_csv = export_canonical_val_predictions(prob_local, val_photos, out_root / "predict")
    ev_local = run_stitched_eval(
        pred_csv, out_root / "eval",
        args.source_root, args.records, args.mask_root, args.cache_root, args.threshold,
    )
    print("[v4] " + _brief(ev_local, f"LOCAL_ONLY thr={args.threshold:.2f}"), flush=True)

    # 2. Zero-disk-write in-RAM threshold sweep on standalone Stage-2 + Decoupled Whole+Local Fusion
    gt_skels = {ph["source_id"]: skeletonize(ph["mask_orig"] > 0) for ph in val_photos}
    best_loc_thr, loc_curve = inram_calibrate_threshold(prob_local, val_photos, gt_skels)
    print(
        f"[v4] [LOCAL_CAL best_thr={best_loc_thr['threshold']:.2f}] "
        f"MacIoU={best_loc_thr['macro_iou']:.4f} CL0.5={best_loc_thr['cl_05pct']:.4f} "
        f"CL1.0_Mac={best_loc_thr['cl_10pct_macro']:.4f} CL1.0_Mic={best_loc_thr['cl_10pct_micro']:.4f}",
        flush=True,
    )

    # 3. Decoupled Whole (Stage-1) + Local (Stage-2) Fusion -> official evaluate_stitched_v2.py!
    w_g = float(args.fusion_global_weight)
    prob_fused = {
        ph["source_id"]: np.clip(w_g * ph["_v4"]["pg_native"] + (1.0 - w_g) * prob_local[ph["source_id"]], 0.0, 1.0).astype(np.float32)
        for ph in val_photos
    }
    best_fus_thr, fus_curve = inram_calibrate_threshold(prob_fused, val_photos, gt_skels)

    # Write temporary predict_fused, run UNMODIFIED evaluate_stitched_v2.py at BOTH 0.50 and best_val_thr, then clean predict_fused to save 175 MB!
    tmp_pred_fused = out_root / "_tmp_predict_fused"
    fus_csv = export_canonical_val_predictions(prob_fused, val_photos, tmp_pred_fused)
    ev_fus_50 = run_stitched_eval(
        fus_csv, out_root / "eval_fused_050",
        args.source_root, args.records, args.mask_root, args.cache_root, 0.50,
    )
    # Remove duplicate per_photo rasters in eval_fused_050 (kept in eval_fused_cal) to save ~95 MB/run
    shutil.rmtree(out_root / "eval_fused_050" / "per_photo", ignore_errors=True)
    print("[v4] " + _brief(ev_fus_50, f"FUSED(wG={w_g:.2f}) thr=0.50"), flush=True)

    cal_thr = float(best_fus_thr["threshold"])
    ev_fus_cal = run_stitched_eval(
        fus_csv, out_root / "eval_fused_cal",
        args.source_root, args.records, args.mask_root, args.cache_root, cal_thr,
    )
    print("[v4] " + _brief(ev_fus_cal, f"FUSED(wG={w_g:.2f}) cal_thr={cal_thr:.2f}"), flush=True)
    shutil.rmtree(tmp_pred_fused, ignore_errors=True)

    cal_report = {
        "fusion_global_weight": w_g,
        "local_best_thr": best_loc_thr,
        "local_curve": loc_curve,
        "fused_best_thr": best_fus_thr,
        "fused_curve": fus_curve,
    }
    (out_root / "val_calibration_summary.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    return ev_fus_cal


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=V4_VARIANTS, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage1-ckpt", type=Path, default=DEFAULT_STAGE1_CKPT)
    p.add_argument("--stage1-cache-dir", type=Path, default=None)
    p.add_argument("--source-root", type=Path, default=SOURCE_DEFAULT)
    p.add_argument("--records", type=Path, default=RECORDS_DEFAULT)
    p.add_argument("--mask-root", type=Path, default=MASK_DEFAULT)
    p.add_argument("--cache-root", type=Path, default=CACHE_DEFAULT)
    p.add_argument("--no-clahe", action="store_true")
    p.add_argument("--loss", default="wbce_dice_sdm")
    p.add_argument("--pos-weight", type=float, default=3.5)
    p.add_argument("--boundary-weight", type=float, default=0.15)
    p.add_argument("--cldice-weight", type=float, default=0.20)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--samples-per-photo", type=int, default=6)
    p.add_argument("--canon-max-long", type=int, default=1536)
    p.add_argument("--whole-size", type=int, default=1024)
    p.add_argument("--prior-dropout", type=float, default=0.20)
    p.add_argument("--global-dropout", type=float, default=0.30)
    p.add_argument("--fusion-global-weight", type=float, default=0.45)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--threshold", type=float, default=0.50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_v4_experiment(parse_args())
