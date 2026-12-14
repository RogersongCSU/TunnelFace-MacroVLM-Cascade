"""Global-Local Dual-Scale ConvNeXt-Tiny + Multi-Scale Residual Spatial FiLM (v3).

Solves three verified failure modes from the v2 failure autopsy on dataset1207:
  1. 8x resolution mismatch (1008 -> 8064 px) & lost long-range fault continuity
     under isolated 512x512 native crops -> Canonical working scale (<=1536 px) +
     Shared-Encoder Global (768x768) & Local (512x512) coordinate-aligned fusion.
  2. Over-reliance on P5 (soft-fallback blackout when w_sam yields low P5 confidence)
     -> Stochastic Prior Modality Dropout (attenuating P5 / dropping priors in training).
  3. Weak 2015 ResNet34 frozen-BN backbone & noisy isolated FP dots -> Modern
     ConvNeXt-Tiny backbone (offline cached weights) + bf16 AMP + flip TTA.

Strictly adheres to the leak-free train(58) / val(20) protocol and outputs exact
canonical 175-tile predictions.csv evaluated by the UNMODIFIED evaluate_stitched_v2.py
against 100% native-resolution expert ground truth.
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
import subprocess
import sys
import time


import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import convnext_tiny

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from baselines_v2 import resolve_baseline_weights  # noqa: E402
from losses_v2 import EPS as LOSS_EPS, RegionLoss  # noqa: E402
from models_v2 import DoubleConv  # noqa: E402


def fast_signed_distance_map(target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Exact Euclidean signed distance map matching losses_v2.signed_distance_map using OpenCV SIMD (8-12x faster)."""
    t = target > 0.5
    v = valid > 0.5
    fg = t & v
    bg = (~t) & v
    res = np.zeros(t.shape, dtype=np.float32)
    if fg.any() and bg.any():
        d_out = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        d_in = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        res[bg] = d_out[bg]
        res[fg] = -d_in[fg]
        res /= math.hypot(*t.shape)
        np.clip(res, -1.0, 1.0, out=res)
    return res


class FastDualScaleLoss(nn.Module):
    """Mathematically identical to losses_v2.RegionLoss (+ optional Soft-Jaccard IoU blend), zero GPU-stall SDM."""

    def __init__(self, loss: str = "wbce_dice_sdm", pos_weight: float = 3.0,
                 boundary_weight: float = 0.15, cldice_weight: float = 0.20, skeleton_iterations: int = 12):
        super().__init__()
        self.loss = loss
        self.pos_weight = float(pos_weight)
        self.boundary_weight = float(boundary_weight)
        fb_loss = "wbce_dice_sdm" if loss == "wbce_iou_dice_sdm" else loss
        self.fallback = RegionLoss(
            loss=fb_loss, pos_weight=pos_weight, boundary_weight=boundary_weight,
            cldice_weight=cldice_weight, skeleton_iterations=skeleton_iterations,
        )

    def forward(self, logits: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor, phi: torch.Tensor | None = None) -> torch.Tensor:
        if self.loss not in ("wbce_dice_sdm", "wbce_iou_dice_sdm") or phi is None or not self.boundary_weight:
            return self.fallback(logits, mask, valid)
        logits = logits.float()
        y = ((mask > 0.5) & (valid > 0.5)).float()
        v = valid > 0.5
        logits = torch.where(v, logits, 0.0)
        spatial = (1, 2, 3)
        n = v.sum(spatial).float().clamp_min(1.0)
        wbce = F.binary_cross_entropy_with_logits(
            logits, y, reduction="none", pos_weight=logits.new_tensor(self.pos_weight),
        )
        wbce = torch.where(v, wbce, 0.0).sum(spatial) / n
        fg = y.sum(spatial) > 0
        if not fg.any():
            return wbce.mean()
        yf, vf = y[fg], v[fg]
        pf = torch.where(vf, logits[fg].sigmoid(), 0.0)
        tp = (pf * yf).sum(spatial)
        pf_s = pf.sum(spatial)
        yf_s = yf.sum(spatial)
        dice_loss = 1.0 - (2.0 * tp + LOSS_EPS) / (pf_s + yf_s + LOSS_EPS)
        if self.loss == "wbce_iou_dice_sdm":
            iou_loss = 1.0 - (tp + LOSS_EPS) / (pf_s + yf_s - tp + LOSS_EPS)
            reg_loss = 0.5 * iou_loss + 0.5 * dice_loss
        else:
            reg_loss = dice_loss
        total = 0.5 * (wbce[fg] + reg_loss)
        phi_f = phi[fg].to(device=pf.device, dtype=pf.dtype)
        total = total + self.boundary_weight * ((pf - yf) * phi_f).sum(spatial) / n[fg]
        return (total.sum() + wbce[~fg].sum()) / wbce.numel()


PROJECT = CODE_DIR.parent
SOURCE_DEFAULT: Path | None = None
CACHE_DEFAULT = PROJECT / "outputs/p1_whole_priors/cache"
MASK_DEFAULT = PROJECT / "outputs/returned_trainval"
RECORDS_DEFAULT = MASK_DEFAULT / "records.csv"
EVALUATOR = CODE_DIR / "evaluate_stitched_v2.py"

V3_VARIANTS = (
    "convnext_rgb_tile",      # Pure RGB ConvNeXt-Tiny on canonical <=1536 tiles (no prior, no global)
    "convnext_film_whole",    # ConvNeXt-Tiny + 5ch FiLM on canonical 1024x1024 whole face
    "convnext_rgb_dual",      # Shared-encoder Global + Local ConvNeXt-Tiny WITHOUT VLM prior
    "convnext_film_dual",     # Full method: Shared-encoder Global + Local ConvNeXt-Tiny + 5ch FiLM + Prior Dropout
)

PRED_COLUMNS = (
    "tile_id", "source_id", "split", "x0", "y0", "x1", "y1", "width", "height",
    "source_width", "source_height", "source_image_sha256", "image_sha256",
    "probability_path", "prediction_sha256", "study_mode",
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Geometry & Letterbox Helpers (exact coordinate alignment)
# =============================================================================
def letterbox_meta(w: int, h: int, target: int) -> tuple[int, int, int, int]:
    """Return (new_w, new_h, pad_x, pad_y) for aspect-preserving letterbox into target x target."""
    scale = target / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    px = (target - nw) // 2
    py = (target - nh) // 2
    return nw, nh, px, py


def letterbox_array(arr: np.ndarray, target: int, interp: int, is_mask: bool = False) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Letterbox HxW or HxWxC array into target x target; return (padded, valid_mask, meta)."""
    h, w = arr.shape[:2]
    nw, nh, px, py = letterbox_meta(w, h, target)
    if is_mask:
        resized = cv2.resize(arr.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
        resized = (resized > 0.15).astype(np.float32)
    else:
        resized = cv2.resize(arr, (nw, nh), interpolation=interp)

    if arr.ndim == 2:
        canvas = np.zeros((target, target), dtype=resized.dtype)
        canvas[py:py + nh, px:px + nw] = resized
    else:
        canvas = np.zeros((target, target, arr.shape[2]), dtype=resized.dtype)
        canvas[py:py + nh, px:px + nw] = resized
    valid = np.zeros((target, target), dtype=np.float32)
    valid[py:py + nh, px:px + nw] = 1.0
    return canvas, valid, (nw, nh, px, py)


def unletterbox_prob(prob_sq: np.ndarray, orig_w: int, orig_h: int, target: int) -> np.ndarray:
    """Invert letterbox from target x target float32 map back to exact native (orig_h, orig_w)."""
    nw, nh, px, py = letterbox_meta(orig_w, orig_h, target)
    crop = prob_sq[py:py + nh, px:px + nw]
    return cv2.resize(crop.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def canonical_resize_size(w: int, h: int, max_long: int) -> tuple[int, int]:
    if max(w, h) <= max_long:
        return w, h
    s = max_long / max(w, h)
    return max(32, int(round(w * s))), max(32, int(round(h * s)))


def build_box_sampling_grid(box_norm: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Build F.grid_sample sampling grid [B, out_h, out_w, 2] in [-1, 1] from normalized [x0, y0, x1, y1] in [0, 1]."""
    B = box_norm.shape[0]
    dev = box_norm.device
    dtype = box_norm.dtype
    # Pixel centers in [0, 1] within the crop box (align_corners=False convention)
    u = (torch.arange(out_w, device=dev, dtype=dtype) + 0.5) / out_w  # [out_w]
    v = (torch.arange(out_h, device=dev, dtype=dtype) + 0.5) / out_h  # [out_h]
    x0 = box_norm[:, 0:1]  # [B, 1]
    y0 = box_norm[:, 1:2]
    x1 = box_norm[:, 2:3]
    y1 = box_norm[:, 3:4]
    gx = (x0 + (x1 - x0) * u[None, :]) * 2.0 - 1.0  # [B, out_w]
    gy = (y0 + (y1 - y0) * v[None, :]) * 2.0 - 1.0  # [B, out_h]
    grid_x = gx[:, None, :].expand(B, out_h, out_w)
    grid_y = gy[:, :, None].expand(B, out_h, out_w)
    return torch.stack((grid_x, grid_y), dim=-1)


# =============================================================================
# Model Components: Enhanced Residual Spatial FiLM + Global-Local ConvNeXt U-Net
# =============================================================================
class ResidualSpatialFiLM(nn.Module):
    """Zero-initialized residual spatial FiLM with slightly stronger init std (0.02) so alpha wakes cleanly."""

    def __init__(self, cond_channels: int, feat_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cond_channels, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 2 * feat_channels, 3, padding=1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        ctx = F.interpolate(cond.to(feat), size=feat.shape[-2:], mode="bilinear", align_corners=False)
        gamma, beta = self.net(ctx).chunk(2, dim=1)
        return feat * (1.0 + self.alpha * gamma.tanh()) + self.alpha * beta


class GlobalContextGate(nn.Module):
    """Zero-initialized residual projection fusing ROI-aligned global decoder features into local decoder."""

    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        nn.init.normal_(self.proj[-1].weight, std=0.02)
        nn.init.zeros_(self.proj[-1].bias)
        self.eta = nn.Parameter(torch.zeros(()))

    def forward(self, local_feat: torch.Tensor, global_feat: torch.Tensor, box_norm: torch.Tensor) -> torch.Tensor:
        grid = build_box_sampling_grid(box_norm.to(dtype=global_feat.dtype), local_feat.shape[-2], local_feat.shape[-1])
        aligned = F.grid_sample(global_feat, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return local_feat + self.eta * self.proj(aligned)


class ConvNeXtDualScaleFiLMNet(nn.Module):
    """Shared-encoder ConvNeXt-Tiny U-Net supporting single-scale tile, whole-image, and global-local dual-scale."""

    def __init__(self, variant: str, weights_path: Path | None):
        super().__init__()
        if variant not in V3_VARIANTS:
            raise ValueError(f"Unsupported v3 variant: {variant}")
        self.variant = variant
        self.use_prior = variant in ("convnext_film_whole", "convnext_film_dual")
        self.is_dual = variant in ("convnext_rgb_dual", "convnext_film_dual")

        self.register_buffer("rgb_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)

        net = convnext_tiny(weights=None)
        if weights_path is not None:
            net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
        self.encoder = net.features  # stages at 1/4(96), 1/8(192), 1/16(384), 1/32(768)

        # Shared mid-to-high decoder blocks (256, 128, 64) + shallow high-res protection (32, 32)
        self.dec3 = DoubleConv(768 + 384, 256)  # 1/16
        self.dec2 = DoubleConv(256 + 192, 128)  # 1/8
        self.dec1 = DoubleConv(128 + 96, 64)    # 1/4
        self.half_res = DoubleConv(64, 32)      # 1/2 (no prior)
        self.full_res = DoubleConv(32 + 3, 32)  # 1/1 + RGB skip (no prior)
        self.head = nn.Conv2d(32, 1, 1)

        # Global auxiliary head (lightweight 1/4 -> full-res upsample or shared shallow head)
        if self.is_dual:
            self.global_head = nn.Sequential(
                nn.Conv2d(64, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.SiLU(),
                nn.Conv2d(32, 1, 1),
            )
            self.global_gates = nn.ModuleDict({
                "dec3": GlobalContextGate(256),
                "dec2": GlobalContextGate(128),
                "dec1": GlobalContextGate(64),
            })
        else:
            self.global_head = None
            self.global_gates = nn.ModuleDict()

        # Prior FiLM modulators on mid-to-high decoder stages (1/16, 1/8, 1/4)
        self.prior_films = nn.ModuleDict()
        if self.use_prior:
            # In dual mode, local FiLM receives [5ch VLM prior + 1ch ROI-aligned global crack prob] = 6ch
            # while global branch FiLM receives [5ch VLM prior] = 5ch.
            for name, ch in (("dec3", 256), ("dec2", 128), ("dec1", 64)):
                self.prior_films[name] = ResidualSpatialFiLM(5, ch)
            if self.is_dual:
                self.prob_films = nn.ModuleDict({
                    name: ResidualSpatialFiLM(1, ch) for name, ch in (("dec3", 256), ("dec2", 128), ("dec1", 64))
                })
            else:
                self.prob_films = nn.ModuleDict()
        else:
            self.prob_films = nn.ModuleDict()
            if self.is_dual:
                self.prob_films = nn.ModuleDict({
                    name: ResidualSpatialFiLM(1, ch) for name, ch in (("dec3", 256), ("dec2", 128), ("dec1", 64))
                })

    def encode(self, rgb: torch.Tensor) -> list[torch.Tensor]:
        x = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        feats = []
        for i, m in enumerate(self.encoder):
            x = m(x)
            if i % 2 == 1:
                feats.append(x)  # [1/4(96), 1/8(192), 1/16(384), 1/32(768)]
        return feats

    def decode_global(self, rgb_g: torch.Tensor, prior_g: torch.Tensor | None) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        f1, f2, f3, f4 = self.encode(rgb_g)
        d3 = self.dec3(torch.cat((F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3), dim=1))
        if self.use_prior and prior_g is not None:
            d3 = self.prior_films["dec3"](d3, prior_g)
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2), dim=1))
        if self.use_prior and prior_g is not None:
            d2 = self.prior_films["dec2"](d2, prior_g)
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1), dim=1))
        if self.use_prior and prior_g is not None:
            d1 = self.prior_films["dec1"](d1, prior_g)

        if self.global_head is not None:
            # Dual mode: lightweight auxiliary global logit map upsampled to global input resolution
            g_logit = F.interpolate(self.global_head(d1), size=rgb_g.shape[-2:], mode="bilinear", align_corners=False)
        else:
            # Pure whole-image mode: full shallow high-res decoder + RGB skip
            h_res = self.half_res(F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False))
            f_res = self.full_res(torch.cat((F.interpolate(h_res, size=rgb_g.shape[-2:], mode="bilinear", align_corners=False), rgb_g), dim=1))
            g_logit = self.head(f_res)
        return {"dec3": d3, "dec2": d2, "dec1": d1}, g_logit

    def decode_local(
        self,
        rgb_loc: torch.Tensor,
        prior_loc: torch.Tensor | None,
        global_feats: dict[str, torch.Tensor] | None = None,
        global_prob: torch.Tensor | None = None,
        box_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        f1, f2, f3, f4 = self.encode(rgb_loc)
        # Pre-slice aligned global crack probability for the local crop if dual mode
        prob_aligned = None
        if self.is_dual and global_prob is not None and box_norm is not None:
            grid_p = build_box_sampling_grid(box_norm.to(dtype=global_prob.dtype), rgb_loc.shape[-2] // 4, rgb_loc.shape[-1] // 4)
            prob_aligned = F.grid_sample(global_prob, grid_p, mode="bilinear", padding_mode="border", align_corners=False)

        d = f4
        for name, dec, skip in (("dec3", self.dec3, f3), ("dec2", self.dec2, f2), ("dec1", self.dec1, f1)):
            d = dec(torch.cat((F.interpolate(d, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), dim=1))
            if self.use_prior and prior_loc is not None:
                d = self.prior_films[name](d, prior_loc)
            if self.is_dual and global_feats is not None and box_norm is not None:
                d = self.global_gates[name](d, global_feats[name], box_norm)
            if self.is_dual and prob_aligned is not None:
                d = self.prob_films[name](d, prob_aligned)

        # Shallow high-resolution RGB protection (NO coarse prior injected here)
        h_res = self.half_res(F.interpolate(d, scale_factor=2.0, mode="bilinear", align_corners=False))
        f_res = self.full_res(torch.cat((F.interpolate(h_res, size=rgb_loc.shape[-2:], mode="bilinear", align_corners=False), rgb_loc), dim=1))
        return self.head(f_res)

    def forward(
        self,
        rgb_loc: torch.Tensor,
        prior_loc: torch.Tensor | None = None,
        rgb_g: torch.Tensor | None = None,
        prior_g: torch.Tensor | None = None,
        box_norm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.variant == "convnext_film_whole":
            _, logit = self.decode_global(rgb_loc, prior_loc)
            return logit, None
        if not self.is_dual:
            return self.decode_local(rgb_loc, prior_loc), None

        assert rgb_g is not None and box_norm is not None
        g_feats, g_logit = self.decode_global(rgb_g, prior_g)
        g_prob = g_logit.detach().sigmoid()
        loc_logit = self.decode_local(rgb_loc, prior_loc, g_feats, g_prob, box_norm)
        return loc_logit, g_logit

    def gate_summary(self) -> dict[str, float]:
        out = {}
        for k, m in self.prior_films.items():
            out[f"alpha_{k}"] = round(float(m.alpha.detach().cpu()), 4)
        for k, m in self.global_gates.items():
            out[f"eta_{k}"] = round(float(m.eta.detach().cpu()), 4)
        for k, m in self.prob_films.items():
            out[f"beta_{k}"] = round(float(m.alpha.detach().cpu()), 4)
        return out


# =============================================================================
# In-RAM Preloaded Multi-Scale Tunnel Face Dataset (Zero Disk I/O Bottleneck!)
# =============================================================================
def load_split_photos(records_csv: Path, source_root: Path, mask_root: Path, cache_root: Path, split: str) -> list[dict]:
    """Load split source metadata strictly from train or val (never test/quarantine)."""
    if split not in ("train", "val"):
        raise ValueError(f"dualscale_v3 permits train/val only, got {split!r}")
    manifest_dir = source_root / "data/annotation_tiles_512_20261202"
    src_rows = {}
    with (manifest_dir / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            sid = r.get("source_id") or r.get("sample_id")
            src_rows[sid] = r

    # Collect unique sources appearing in records.csv for this split
    sids = set()
    tiles_by_sid: dict[str, list[dict]] = {}
    with records_csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            sid = r.get("source_id") or r.get("sample_id")
            sids.add(sid)
            tiles_by_sid.setdefault(sid, []).append(r)

    raw_dir = source_root.parent / "data/raw"
    photos = []
    for sid in sorted(sids):
        img_path = raw_dir / f"{sid}.jpg"
        mask_path = mask_root / "whole_masks" / split / f"{sid}.png"
        prior_path = cache_root / split / f"{sid}.npz"
        with Image.open(img_path) as im:
            try:
                im.seek(0)
            except EOFError:
                pass
            rgb = np.array(im.convert("RGB"), copy=True)
        mask = (np.array(Image.open(mask_path), copy=True) > 0).astype(np.uint8)
        with np.load(prior_path, allow_pickle=False) as z:
            priors = z["priors"].astype(np.float32)  # [5, Hc, Wc]
        photos.append({
            "source_id": sid,
            "orig_w": rgb.shape[1],
            "orig_h": rgb.shape[0],
            "rgb_orig": rgb,
            "mask_orig": mask,
            "priors_orig": priors,
            "tiles": tiles_by_sid[sid],
        })
    return photos


class DualScaleTrainDataset(Dataset):
    """Photo-balanced in-RAM dataset providing synchronized Global + Local crops with Prior Dropout."""

    def __init__(
        self,
        photos: list[dict],
        *,
        variant: str,
        samples_per_photo: int = 8,
        crop_size: int = 512,
        canon_max_long: int = 1536,
        global_size: int = 768,
        whole_size: int = 1024,
        prior_dropout_p: float = 0.20,
        seed: int = 42,
    ):
        self.variant = variant
        self.is_whole_only = (variant == "convnext_film_whole")
        self.is_dual = variant in ("convnext_rgb_dual", "convnext_film_dual")
        self.use_prior = variant in ("convnext_film_whole", "convnext_film_dual")
        self.samples_per_photo = samples_per_photo
        self.crop_size = crop_size
        self.global_size = global_size
        self.whole_size = whole_size
        self.prior_dropout_p = prior_dropout_p
        self.seed = seed
        self.epoch = 0

        # Precompute canonical working arrays in RAM (fast!)
        self.items = []
        for p in photos:
            rgb_o, mask_o, pri_o = p["rgb_orig"], p["mask_orig"], p["priors_orig"]
            # Canonical local scale (<= canon_max_long)
            cw, ch = canonical_resize_size(p["orig_w"], p["orig_h"], canon_max_long)
            if (cw, ch) == (p["orig_w"], p["orig_h"]):
                rgb_c = rgb_o
                mask_c = mask_o.astype(np.float32)
            else:
                rgb_c = cv2.resize(rgb_o, (cw, ch), interpolation=cv2.INTER_AREA)
                mask_c = (cv2.resize(mask_o.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA) > 0.15).astype(np.float32)
            pri_c = np.stack([cv2.resize(pri_o[k], (cw, ch), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)

            # Positive pixel coordinates for crack-focused random cropping (subsampled for speed)
            ys, xs = np.where(mask_c > 0.5)
            if len(ys) > 8000:
                step = max(1, len(ys) // 8000)
                ys, xs = ys[::step], xs[::step]

            # Precomputed letterboxed global view (global_size for dual, whole_size for whole-only)
            g_tgt = whole_size if self.is_whole_only else global_size
            rgb_g, val_g, g_meta = letterbox_array(rgb_c, g_tgt, cv2.INTER_AREA, is_mask=False)
            mask_g, _, _ = letterbox_array(mask_c, g_tgt, cv2.INTER_AREA, is_mask=True)
            phi_g = fast_signed_distance_map(mask_g, val_g)
            pri_g_list = []
            for k in range(5):
                pk, _, _ = letterbox_array(pri_c[k], g_tgt, cv2.INTER_LINEAR, is_mask=False)
                pri_g_list.append(pk)
            pri_g = np.stack(pri_g_list, axis=0)

            self.items.append({
                "source_id": p["source_id"],
                "cw": cw,
                "ch": ch,
                "rgb_c": rgb_c,
                "mask_c": mask_c,
                "pri_c": pri_c,
                "pos_ys": ys,
                "pos_xs": xs,
                "rgb_g": rgb_g,
                "mask_g": mask_g,
                "val_g": val_g,
                "phi_g": phi_g,
                "pri_g": pri_g,
                "g_meta": g_meta,  # (nw, nh, px, py) inside g_tgt
                "g_tgt": g_tgt,
            })

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_photo

    @staticmethod
    def _rgb_jitter(img_t: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        brightness, contrast, gamma = rng.uniform(0.75, 1.25, size=3)
        gains = torch.tensor(rng.uniform(0.90, 1.10, size=3), dtype=img_t.dtype)[:, None, None]
        mean = img_t.mean(dim=(-1, -2), keepdim=True)
        out = ((img_t - mean) * float(contrast) + mean).mul(float(brightness)).clamp(0.0, 1.0).pow(float(gamma))
        sigma = float(rng.uniform(0.0, 0.02))
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
        noise = torch.randn(img_t.shape, generator=gen, dtype=img_t.dtype) * sigma
        return (out * gains + noise).clamp(0.0, 1.0)

    def _apply_prior_dropout(self, prior_t: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """Stochastically attenuate P5 or zero all priors during training to prevent prior-fallback collapse."""
        r = rng.random()
        if r < self.prior_dropout_p * 0.5:
            # Simulate low w_sam / weak m_rock fallback on P5 while preserving P1:4
            scale = float(rng.uniform(0.0, 0.35))
            p = prior_t.clone()
            p[4] = p[4] * scale
            return p
        if r < self.prior_dropout_p:
            return torch.zeros_like(prior_t)
        return prior_t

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

        if self.is_whole_only:
            k90 = int(rng.integers(4))
            rgb_np = item["rgb_g"]
            mask_np = item["mask_g"]
            val_np = item["val_g"]
            pri_np = item["pri_g"]
            phi_np = item["phi_g"]

            # Fast OpenCV SIMD affine (p=0.6) instead of slow CPU F.grid_sample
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
                mask_np = cv2.warpAffine(mask_np, M, (sz, sz), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                val_np = cv2.warpAffine(val_np, M, (sz, sz), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                pri_np = np.stack([
                    cv2.warpAffine(pri_np[k], M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    for k in range(5)
                ], axis=0)
                phi_np = fast_signed_distance_map(mask_np, val_np)

            rgb = self._flip_rot(torch.from_numpy(rgb_np).permute(2, 0, 1).float().div_(255.0), fh, fv, k90)
            mask = self._flip_rot(torch.from_numpy(mask_np[None]).float(), fh, fv, k90)
            val = self._flip_rot(torch.from_numpy(val_np[None]).float(), fh, fv, k90)
            phi = self._flip_rot(torch.from_numpy(phi_np[None]).float(), fh, fv, k90)
            pri = self._flip_rot(torch.from_numpy(pri_np).float(), fh, fv, k90)

            rgb = self._rgb_jitter(rgb, rng)
            pri = self._apply_prior_dropout(pri, rng)
            return {"rgb_loc": rgb, "mask_loc": mask, "valid_loc": val, "phi_loc": phi, "prior_loc": pri}

        # --- Local Crop (and synchronized Global View for dual mode) ---
        ch, cw = item["ch"], item["cw"]
        cs = self.crop_size
        # Random zoom scale in [0.85, 1.15] realized by cropping a box of size crop_box_s and resizing to cs
        zoom = float(rng.uniform(0.85, 1.15)) if rng.random() < 0.7 else 1.0
        box_s = max(128, min(min(ch, cw), int(round(cs / zoom))))

        if len(item["pos_ys"]) > 0 and rng.random() < 0.65:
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
        mask_crop = item["mask_c"][y0:y1, x0:x1]
        pri_crop = item["pri_c"][:, y0:y1, x0:x1]

        if box_s != cs:
            rgb_crop = cv2.resize(rgb_crop, (cs, cs), interpolation=cv2.INTER_LINEAR)
            mask_crop = (cv2.resize(mask_crop, (cs, cs), interpolation=cv2.INTER_AREA) > 0.15).astype(np.float32)
            pri_crop = np.stack([cv2.resize(pri_crop[k], (cs, cs), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)

        phi_crop = fast_signed_distance_map(mask_crop, np.ones((cs, cs), dtype=np.float32))
        rgb_loc = torch.from_numpy(rgb_crop).permute(2, 0, 1).float().div_(255.0)
        mask_loc = torch.from_numpy(mask_crop[None]).float()
        valid_loc = torch.ones((1, cs, cs), dtype=torch.float32)
        phi_loc = torch.from_numpy(phi_crop[None]).float()
        pri_loc = torch.from_numpy(pri_crop).float()

        # Synchronized H/V flips on BOTH local crop and global image -> exact coordinate transform!
        rgb_loc = self._flip_rot(rgb_loc, fh, fv, 0)
        mask_loc = self._flip_rot(mask_loc, fh, fv, 0)
        phi_loc = self._flip_rot(phi_loc, fh, fv, 0)
        pri_loc = self._flip_rot(pri_loc, fh, fv, 0)

        # Shared photometric jitter parameters for global & local coherence
        # (independent tiny sensor noise, same tone curve)
        brightness, contrast, gamma = rng.uniform(0.75, 1.25, size=3)
        gains = torch.tensor(rng.uniform(0.90, 1.10, size=3), dtype=torch.float32)[:, None, None]
        sigma = float(rng.uniform(0.0, 0.02))

        def apply_tone(t: torch.Tensor) -> torch.Tensor:
            m = t.mean(dim=(-1, -2), keepdim=True)
            out = ((t - m) * float(contrast) + m).mul(float(brightness)).clamp(0.0, 1.0).pow(float(gamma))
            gen = torch.Generator().manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
            noise = torch.randn(t.shape, generator=gen, dtype=t.dtype) * sigma
            return (out * gains + noise).clamp(0.0, 1.0)

        rgb_loc = apply_tone(rgb_loc)

        # Prior dropout synchronized across global and local
        p_drop_r = rng.random()
        p5_scale = float(rng.uniform(0.0, 0.35))

        def apply_pdrop(pt: torch.Tensor) -> torch.Tensor:
            if p_drop_r < self.prior_dropout_p * 0.5:
                q = pt.clone()
                q[4] = q[4] * p5_scale
                return q
            if p_drop_r < self.prior_dropout_p:
                return torch.zeros_like(pt)
            return pt

        pri_loc = apply_pdrop(pri_loc)

        sample = {
            "rgb_loc": rgb_loc,
            "mask_loc": mask_loc,
            "valid_loc": valid_loc,
            "phi_loc": phi_loc,
            "prior_loc": pri_loc,
        }

        if self.is_dual:
            nw, nh, px, py = item["g_meta"]
            gtgt = float(item["g_tgt"])
            # Exact normalized box inside the unflipped global letterbox [0, 1]
            gx0 = (px + (x0 / cw) * nw) / gtgt
            gx1 = (px + (x1 / cw) * nw) / gtgt
            gy0 = (py + (y0 / ch) * nh) / gtgt
            gy1 = (py + (y1 / ch) * nh) / gtgt
            if fh:
                gx0, gx1 = 1.0 - gx1, 1.0 - gx0
            if fv:
                gy0, gy1 = 1.0 - gy1, 1.0 - gy0

            rgb_g = torch.from_numpy(item["rgb_g"]).permute(2, 0, 1).float().div_(255.0)
            mask_g = torch.from_numpy(item["mask_g"][None]).float()
            val_g = torch.from_numpy(item["val_g"][None]).float()
            phi_g = torch.from_numpy(item["phi_g"][None]).float()
            pri_g = torch.from_numpy(item["pri_g"]).float()

            rgb_g = apply_tone(self._flip_rot(rgb_g, fh, fv, 0))
            mask_g = self._flip_rot(mask_g, fh, fv, 0)
            val_g = self._flip_rot(val_g, fh, fv, 0)
            phi_g = self._flip_rot(phi_g, fh, fv, 0)
            pri_g = apply_pdrop(self._flip_rot(pri_g, fh, fv, 0))

            sample.update({
                "rgb_g": rgb_g,
                "mask_g": mask_g,
                "valid_g": val_g,
                "phi_g": phi_g,
                "prior_g": pri_g,
                "box_norm": torch.tensor([gx0, gy0, gx1, gy1], dtype=torch.float32),
            })
        return sample


# =============================================================================
# Fast Native-Resolution Validation & Full TTA Inference
# =============================================================================
def _gaussian_weight_2d(size: int) -> np.ndarray:
    ax = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    w = np.exp(-0.5 * (xx ** 2 + yy ** 2) / (0.45 ** 2)).astype(np.float32)
    return np.maximum(w, 0.05)


def precache_val_views(
    val_photos: list[dict],
    *,
    canon_max_long: int = 1536,
    global_size: int = 768,
    whole_size: int = 1024,
) -> None:
    """Precompute canonical & letterboxed val views once in RAM (avoids resizing 8064x6048 every epoch)."""
    for ph in val_photos:
        orig_w, orig_h = ph["orig_w"], ph["orig_h"]
        rgb_o, pri_o = ph["rgb_orig"], ph["priors_orig"]
        cw, ch = canonical_resize_size(orig_w, orig_h, canon_max_long)
        rgb_c = rgb_o if (cw, ch) == (orig_w, orig_h) else cv2.resize(rgb_o, (cw, ch), interpolation=cv2.INTER_AREA)
        pri_c = np.stack([cv2.resize(pri_o[k], (cw, ch), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
        rgb_g, _, g_meta = letterbox_array(rgb_c, global_size, cv2.INTER_AREA, is_mask=False)
        pri_g = np.stack([letterbox_array(pri_c[k], global_size, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0)
        rgb_w, _, _ = letterbox_array(rgb_o, whole_size, cv2.INTER_AREA, is_mask=False)
        pri_w = np.stack([letterbox_array(pri_o[k], whole_size, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0)
        ph["_cache"] = {
            "cw": cw, "ch": ch,
            "rgb_c": rgb_c, "pri_c": pri_c,
            "rgb_g": rgb_g, "pri_g": pri_g, "g_meta": g_meta,
            "rgb_w": rgb_w, "pri_w": pri_w,
        }


@torch.inference_mode()
def predict_whole_photo_prob(
    model: ConvNeXtDualScaleFiLMNet,
    photo: dict,
    device: torch.device,
    *,
    canon_max_long: int = 1536,
    crop_size: int = 512,
    stride: int = 320,
    global_size: int = 768,
    whole_size: int = 1024,
    global_blend: float = 0.35,
    use_tta: bool = True,
    tile_batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return (fused_native_prob, global_native_prob, local_native_prob) in native [orig_h, orig_w]."""
    model.eval()
    orig_w, orig_h = photo["orig_w"], photo["orig_h"]
    rgb_o, pri_o = photo["rgb_orig"], photo["priors_orig"]
    cache = photo.get("_cache")

    # Helper for pure whole-image mode
    if model.variant == "convnext_film_whole":
        if cache is not None:
            rgb_g, pri_g = cache["rgb_w"], cache["pri_w"]
        else:
            rgb_g, _, _ = letterbox_array(rgb_o, whole_size, cv2.INTER_AREA, is_mask=False)
            pri_g = np.stack([letterbox_array(pri_o[k], whole_size, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0)
        rt = torch.from_numpy(rgb_g).permute(2, 0, 1).float().div_(255.0)[None].to(device)
        pt = torch.from_numpy(pri_g).float()[None].to(device)

        flips = [(False, False), (True, False), (False, True), (True, True)] if use_tta else [(False, False)]
        prob_acc = np.zeros((whole_size, whole_size), dtype=np.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for fh, fv in flips:
                r_in = rt.flip(-1) if fh else rt
                p_in = pt.flip(-1) if fh else pt
                if fv:
                    r_in, p_in = r_in.flip(-2), p_in.flip(-2)
                logit, _ = model(r_in, p_in)
                pr = logit.float().sigmoid()
                if fv:
                    pr = pr.flip(-2)
                if fh:
                    pr = pr.flip(-1)
                prob_acc += pr[0, 0].cpu().numpy()
        prob_sq = prob_acc / len(flips)
        native = unletterbox_prob(prob_sq, orig_w, orig_h, whole_size)
        return np.clip(native, 0.0, 1.0), native, None

    # Canonical working photo for local sliding window
    if cache is not None:
        cw, ch = cache["cw"], cache["ch"]
        rgb_c, pri_c = cache["rgb_c"], cache["pri_c"]
    else:
        cw, ch = canonical_resize_size(orig_w, orig_h, canon_max_long)
        rgb_c = rgb_o if (cw, ch) == (orig_w, orig_h) else cv2.resize(rgb_o, (cw, ch), interpolation=cv2.INTER_AREA)
        pri_c = np.stack([cv2.resize(pri_o[k], (cw, ch), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)

    # Global branch encoding (if dual mode)
    global_native = None
    g_feats_cache: dict[tuple[bool, bool], tuple[dict[str, torch.Tensor], torch.Tensor]] = {}
    g_meta = cache["g_meta"] if cache is not None else letterbox_meta(cw, ch, global_size)
    if model.is_dual:
        if cache is not None:
            rgb_g, pri_g, g_meta = cache["rgb_g"], cache["pri_g"], cache["g_meta"]
        else:
            rgb_g, _, g_meta = letterbox_array(rgb_c, global_size, cv2.INTER_AREA, is_mask=False)
            pri_g = np.stack([letterbox_array(pri_c[k], global_size, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0)
        rt_g = torch.from_numpy(rgb_g).permute(2, 0, 1).float().div_(255.0)[None].to(device)
        pt_g = torch.from_numpy(pri_g).float()[None].to(device) if model.use_prior else None

        g_flips = [(False, False), (True, False), (False, True), (True, True)] if use_tta else [(False, False)]
        g_prob_acc = np.zeros((global_size, global_size), dtype=np.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for fh, fv in g_flips:
                r_in = rt_g.flip(-1) if fh else rt_g
                p_in = (pt_g.flip(-1) if fh else pt_g) if pt_g is not None else None
                if fv:
                    r_in = r_in.flip(-2)
                    p_in = p_in.flip(-2) if p_in is not None else None
                gf, gl = model.decode_global(r_in, p_in)
                gp = gl.float().sigmoid()
                if (fh, fv) in ((False, False), (True, False)):
                    g_feats_cache[(fh, fv)] = (gf, gp)
                gp_un = gp.flip(-2) if fv else gp
                gp_un = gp_un.flip(-1) if fh else gp_un
                g_prob_acc += gp_un[0, 0].cpu().numpy()
        global_native = np.clip(unletterbox_prob(g_prob_acc / len(g_flips), orig_w, orig_h, global_size), 0.0, 1.0)

    # Overlapping sliding-window local tiles (batched for fast GPU throughput) with Gaussian blending + 2x H-flip TTA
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
    nw, nh, px, py = g_meta
    gtgt = float(global_size)

    tile_flips = [(False, False), (True, False)] if use_tta else [(False, False)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for s_idx in range(0, len(coords), tile_batch_size):
            batch_coords = coords[s_idx:s_idx + tile_batch_size]
            r_list, p_list, boxes_raw = [], [], []
            for y0, x0 in batch_coords:
                y1, x1 = y0 + cs, x0 + cs
                rc = rgb_c[y0:y1, x0:x1]
                pc = pri_c[:, y0:y1, x0:x1]
                if cs != crop_size:
                    rc = cv2.resize(rc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                    pc = np.stack([cv2.resize(pc[k], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
                r_list.append(torch.from_numpy(rc).permute(2, 0, 1).float().div_(255.0))
                if model.use_prior:
                    p_list.append(torch.from_numpy(pc).float())
                gx0 = (px + (x0 / cw) * nw) / gtgt
                gx1 = (px + (x1 / cw) * nw) / gtgt
                gy0 = (py + (y0 / ch) * nh) / gtgt
                gy1 = (py + (y1 / ch) * nh) / gtgt
                boxes_raw.append((gx0, gy0, gx1, gy1))

            rt = torch.stack(r_list, dim=0).to(device)
            pt = torch.stack(p_list, dim=0).to(device) if model.use_prior else None
            bsz = rt.shape[0]
            p_acc = np.zeros((bsz, crop_size, crop_size), dtype=np.float32)

            for fh, fv in tile_flips:
                r_in = rt.flip(-1) if fh else rt
                p_in = (pt.flip(-1) if fh else pt) if pt is not None else None
                if model.is_dual:
                    bn = torch.tensor(
                        [[1.0 - b[2], b[1], 1.0 - b[0], b[3]] if fh else [b[0], b[1], b[2], b[3]] for b in boxes_raw],
                        dtype=torch.float32,
                        device=device,
                    )
                    gf_1, gp_1 = g_feats_cache[(fh, fv)]
                    gf_b = {k: v.expand(bsz, -1, -1, -1) for k, v in gf_1.items()}
                    gp_b = gp_1.expand(bsz, -1, -1, -1)
                    lg = model.decode_local(r_in, p_in, gf_b, gp_b, bn)
                else:
                    lg = model.decode_local(r_in, p_in)
                pr = lg.float().sigmoid()
                if fh:
                    pr = pr.flip(-1)
                p_acc += pr[:, 0].cpu().numpy()
            p_acc /= len(tile_flips)

            for bi, (y0, x0) in enumerate(batch_coords):
                y1, x1 = y0 + cs, x0 + cs
                p_tile = p_acc[bi]
                if cs != crop_size:
                    p_tile = cv2.resize(p_tile, (cs, cs), interpolation=cv2.INTER_LINEAR)
                prob_sum[y0:y1, x0:x1] += p_tile * weight_2d
                w_sum[y0:y1, x0:x1] += weight_2d

    local_canon = prob_sum / np.maximum(w_sum, 1e-6)
    local_native = (
        local_canon if (cw, ch) == (orig_w, orig_h)
        else cv2.resize(local_canon, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    )
    local_native = np.clip(local_native, 0.0, 1.0)
    if global_native is not None:
        fused = np.clip(global_blend * global_native + (1.0 - global_blend) * local_native, 0.0, 1.0)
    else:
        fused = local_native
    return fused, global_native, local_native


def quick_val_macro_iou(
    model: ConvNeXtDualScaleFiLMNet,
    val_photos: list[dict],
    device: torch.device,
    *,
    threshold: float = 0.5,
    canon_max_long: int = 1536,
    global_size: int = 768,
    whole_size: int = 1024,
    global_blend: float = 0.35,
) -> tuple[float, float]:
    """Fast epoch-end native-resolution validation (no TTA during training loop for speed)."""
    ious, dices = [], []
    for ph in val_photos:
        prob, _, _ = predict_whole_photo_prob(
            model, ph, device,
            canon_max_long=canon_max_long,
            global_size=global_size,
            whole_size=whole_size,
            global_blend=global_blend,
            use_tta=False,
        )
        pred = prob >= threshold
        gt = ph["mask_orig"] > 0
        tp = int((pred & gt).sum())
        fp = int((pred & ~gt).sum())
        fn = int((~pred & gt).sum())
        u = tp + fp + fn
        ious.append(tp / u if u else 1.0)
        dices.append(2 * tp / (2 * tp + fp + fn) if u else 1.0)
    return float(np.mean(ious)), float(np.mean(dices))


def export_canonical_val_predictions(
    prob_by_sid: dict[str, np.ndarray],
    val_photos: list[dict],
    out_dir: Path,
) -> Path:
    """Slice native whole-photo probabilities into the exact 175 canonical val tiles for evaluate_stitched_v2.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prob_dir = out_dir / "probabilities"
    prob_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "predictions.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PRED_COLUMNS)
        writer.writeheader()
        for ph in val_photos:
            sid = ph["source_id"]
            whole_prob = prob_by_sid[sid].astype(np.float32)
            for row in ph["tiles"]:
                tid = row["tile_id"]
                x0, y0, x1, y1 = int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"])
                crop = np.ascontiguousarray(whole_prob[y0:y1, x0:x1], dtype=np.float32)
                npy_path = prob_dir / f"{tid}.npy"
                np.save(npy_path, crop, allow_pickle=False)
                entry = {k: row.get(k, "") for k in PRED_COLUMNS}
                entry.update({
                    "probability_path": f"probabilities/{tid}.npy",
                    "prediction_sha256": file_sha256(npy_path),
                    "study_mode": "reviewed_annotations",
                })
                writer.writerow(entry)
    return csv_path


def run_stitched_eval(pred_csv: Path, eval_dir: Path, source_root: Path, records: Path, mask_root: Path, cache_root: Path, threshold: float) -> dict:
    if eval_dir.exists():
        import shutil
        shutil.rmtree(eval_dir)
    cmd = [
        sys.executable, "-B", str(EVALUATOR),
        "--source-root", str(source_root),
        "--records", str(records),
        "--mask-root", str(mask_root),
        "--split", "val",
        "--cache-index", str(cache_root / "val/cache_index.csv"),
        "--predictions", str(pred_csv),
        "--threshold", f"{threshold:.2f}",
        "--output-dir", str(eval_dir),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads((eval_dir / "eval_summary.json").read_text(encoding="utf-8"))


def remove_small_dust(prob: np.ndarray, threshold: float, min_rel_area: float) -> np.ndarray:
    """Optional post-filter removing tiny isolated dust blobs smaller than min_rel_area of image pixels."""
    if min_rel_area <= 0:
        return prob
    mask = (prob >= threshold).astype(np.uint8)
    min_px = max(16, int(round(prob.size * min_rel_area)))
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = prob.copy()
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            out[labels == i] = 0.0
    return out


# =============================================================================
# Main Train + Native Val Evaluation Pipeline
# =============================================================================
def run_one_experiment(args: argparse.Namespace) -> dict:
    seed_all(args.seed)
    dev = torch.device(args.device)
    out_root = Path(args.output_dir)
    train_dir = out_root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    print(f"[v3] Loading train(58) & val(20) into RAM (variant={args.variant}, loss={args.loss}, ep={args.epochs}, bs={args.batch_size})...", flush=True)
    train_photos = load_split_photos(args.records, args.source_root, args.mask_root, args.cache_root, "train")
    val_photos = load_split_photos(args.records, args.source_root, args.mask_root, args.cache_root, "val")
    precache_val_views(val_photos, canon_max_long=args.canon_max_long, global_size=args.global_size, whole_size=args.whole_size)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    ds = DualScaleTrainDataset(
        train_photos,
        variant=args.variant,
        samples_per_photo=args.samples_per_photo,
        crop_size=512,
        canon_max_long=args.canon_max_long,
        global_size=args.global_size,
        whole_size=args.whole_size,
        prior_dropout_p=args.prior_dropout,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Already preloaded in RAM -> zero-copy instant indexing!
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )

    weights_path = resolve_baseline_weights("convnext_tiny_unet", args.source_root)
    model = ConvNeXtDualScaleFiLMNet(args.variant, weights_path).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[v3] Model built: {args.variant} | trainable params = {n_params:,} | weights = {weights_path.name}", flush=True)

    # Separate gentler LR for pretrained ConvNeXt backbone vs freshly initialized decoder/FiLM
    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder."):
            enc_params.append(p)
        else:
            dec_params.append(p)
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
            rgb_loc = batch["rgb_loc"].to(dev, non_blocking=True)
            mask_loc = batch["mask_loc"].to(dev, non_blocking=True)
            valid_loc = batch["valid_loc"].to(dev, non_blocking=True)
            phi_loc = batch["phi_loc"].to(dev, non_blocking=True)
            pri_loc = batch["prior_loc"].to(dev, non_blocking=True) if model.use_prior else None

            rgb_g = batch["rgb_g"].to(dev, non_blocking=True) if model.is_dual else None
            pri_g = (batch["prior_g"].to(dev, non_blocking=True) if (model.is_dual and model.use_prior) else None)
            mask_g = batch["mask_g"].to(dev, non_blocking=True) if model.is_dual else None
            valid_g = batch["valid_g"].to(dev, non_blocking=True) if model.is_dual else None
            phi_g = batch["phi_g"].to(dev, non_blocking=True) if model.is_dual else None
            box_norm = batch["box_norm"].to(dev, non_blocking=True) if model.is_dual else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                loc_logit, g_logit = model(rgb_loc, pri_loc, rgb_g, pri_g, box_norm)
            # Compute loss strictly in float32 for numerical safety on sparse masks
            loss = criterion(loc_logit.float(), mask_loc.float(), valid_loc.float(), phi_loc.float())
            if g_logit is not None and mask_g is not None and valid_g is not None:
                loss_g = criterion(g_logit.float(), mask_g.float(), valid_g.float(), phi_g.float())
                loss = loss + args.global_loss_weight * loss_g

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            updates += 1
            bs = rgb_loc.shape[0]
            ep_loss += float(loss.detach().item()) * bs
            n_samples += bs

        avg_loss = ep_loss / max(1, n_samples)
        val_iou, val_dice = quick_val_macro_iou(
            model, val_photos, dev,
            threshold=args.threshold,
            canon_max_long=args.canon_max_long,
            global_size=args.global_size,
            whole_size=args.whole_size,
            global_blend=args.global_blend,
        )
        if val_iou > best_iou:
            best_iou = val_iou
            best_ep = ep
            torch.save({"model_state": model.state_dict(), "epoch": ep, "val_iou": val_iou, "variant": args.variant},
                       train_dir / "best.pt")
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
        # Exact format recognized by run_experiments_pycharm.py progress bar!
        print(
            f"epoch {ep}/{args.epochs} | updates {updates} | "
            f"train loss {avg_loss:.5f} | val photo macro IoU {val_iou:.5f} | best epoch {best_ep}",
            flush=True,
        )

    elapsed = time.monotonic() - t_start
    peak_vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.type == "cuda" else 0.0
    run_meta = {
        "variant": args.variant,
        "loss": args.loss,
        "seed": args.seed,
        "epochs_completed": args.epochs,
        "best_epoch": best_ep,
        "best_val_photo_macro_iou_notta": best_iou,
        "elapsed_seconds": elapsed,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "trainable_params": n_params,
        "gates_final": model.gate_summary(),
        "status": "complete",
    }
    (train_dir / "run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v3] Training complete in {elapsed:.1f}s ({elapsed / max(1, args.epochs):.2f}s/ep) | peak VRAM = {peak_vram_gb:.2f} GB | best_ep = {best_ep}", flush=True)

    # --- Full Native-Resolution Evaluation with Best Checkpoint + Flip TTA ---
    print(f"[v3] Running full native-resolution val prediction (best epoch={best_ep}, TTA=ON)...", flush=True)
    ckpt = torch.load(train_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prob_fused, prob_global, prob_local = {}, {}, {}
    for ph in val_photos:
        sid = ph["source_id"]
        pf, pg, pl = predict_whole_photo_prob(
            model, ph, dev,
            canon_max_long=args.canon_max_long,
            global_size=args.global_size,
            whole_size=args.whole_size,
            global_blend=args.global_blend,
            use_tta=True,
        )
        prob_fused[sid] = pf
        if pg is not None:
            prob_global[sid] = pg
        if pl is not None:
            prob_local[sid] = pl

    # 1. Raw fused evaluation (strictly comparable, zero post-filtering)
    pred_csv = export_canonical_val_predictions(prob_fused, val_photos, out_root / "predict")
    ev_raw = run_stitched_eval(pred_csv, out_root / "eval", args.source_root, args.records, args.mask_root, args.cache_root, args.threshold)

    def _f(v, spec: str) -> str:
        return "N/A" if v is None else format(float(v), spec)

    def _brief(ev: dict, tag: str) -> str:
        ov = ev["overall"]
        pm = ov["pixel_macro"]
        cl = ov["centerline"]["matches"]
        nr = ov["proxy_regions"]["nonrock"]["fp_per_background_pixel"]
        nr_pm = (nr * 1000.0) if nr is not None else None
        eg = ov["geology_fidelity"]["photo_macro"]["e_geo"]
        return (f"[{tag}] MacIoU={_f(pm['iou'], '.4f')} Dice={_f(pm['dice'], '.4f')} "
                f"(P={_f(pm['precision'], '.3f')} R={_f(pm['recall'], '.3f')}) | "
                f"CL3px={_f(cl['3px']['photo_macro']['f1'], '.4f')} "
                f"CL0.5={_f(cl['0.5pct_diag']['photo_macro']['f1'], '.4f')} "
                f"CL1.0_Mac={_f(cl['1.0pct_diag']['photo_macro']['f1'], '.4f')} "
                f"CL1.0_Mic={_f(cl['1.0pct_diag']['micro']['f1'], '.4f')} | "
                f"NR_FP={_f(nr_pm, '.3f')}‰ E_geo={_f(eg, '.3f')}")

    print("[v3] " + _brief(ev_raw, f"RAW thr={args.threshold:.2f}"), flush=True)

    # 2. Optional light dust-removal diagnostic (blobs < 0.015% of image area) -> saved in eval_denoised/
    prob_clean = {sid: remove_small_dust(p, args.threshold, 0.00015) for sid, p in prob_fused.items()}
    pred_clean_csv = export_canonical_val_predictions(prob_clean, val_photos, out_root / "predict_denoised")
    ev_clean = run_stitched_eval(pred_clean_csv, out_root / "eval_denoised", args.source_root, args.records, args.mask_root, args.cache_root, args.threshold)
    print("[v3] " + _brief(ev_clean, f"DENOISED thr={args.threshold:.2f}"), flush=True)

    # 3. For dual-scale models, also report pure global & pure local branch diagnostics!
    if model.is_dual and prob_global and prob_local:
        for bname, pmap in (("global_branch", prob_global), ("local_branch", prob_local)):
            b_csv = export_canonical_val_predictions(pmap, val_photos, out_root / f"predict_{bname}")
            ev_b = run_stitched_eval(b_csv, out_root / f"eval_{bname}", args.source_root, args.records, args.mask_root, args.cache_root, args.threshold)
            print("[v3] " + _brief(ev_b, bname), flush=True)

    return ev_raw


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=V3_VARIANTS, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--source-root", type=Path, default=SOURCE_DEFAULT)
    p.add_argument("--records", type=Path, default=RECORDS_DEFAULT)
    p.add_argument("--mask-root", type=Path, default=MASK_DEFAULT)
    p.add_argument("--cache-root", type=Path, default=CACHE_DEFAULT)
    p.add_argument("--loss", default="wbce_dice_sdm")
    p.add_argument("--pos-weight", type=float, default=3.0)
    p.add_argument("--boundary-weight", type=float, default=0.15)
    p.add_argument("--cldice-weight", type=float, default=0.20)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--samples-per-photo", type=int, default=6)
    p.add_argument("--canon-max-long", type=int, default=1536)
    p.add_argument("--global-size", type=int, default=768)
    p.add_argument("--whole-size", type=int, default=1024)
    p.add_argument("--global-loss-weight", type=float, default=0.6)
    p.add_argument("--global-blend", type=float, default=0.30)
    p.add_argument("--prior-dropout", type=float, default=0.20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--threshold", type=float, default=0.50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_one_experiment(parse_args())
