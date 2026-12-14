"""Unified CACIE Multi-Benchmark Training, External SOTA Comparison, & Runtime Profiling Suite.

Memory-safe (<3 GB RAM peak even on 50 MP GeoCrack & 743-image S2DS) via:
  - Lazy on-demand disk loading for native-resolution RGB/masks during validation & locked test
  - Compact float16 <=256px spatial prior tensors (32x less RAM; bilinearly upsampled to decoder 1/16..1/4)
  - On-the-fly physically consistent CLAHE & OpenCV-SIMD signed distance maps

Supports 4 benchmarks under strict zero-leakage, native-resolution protocols:
  1. tunnel_face : Multi-tunnel excavation faces (train 58 / val 18 / locked test 19)
  2. deepcrack   : Public DeepCrack benchmark (270 train / 30 val / locked 237 test, 544x384)
  3. geocrack    : Public GeoCrack Nature Scientific Data (49 full-res 12-50MP outcrops, site-grouped split)
  4. s2ds        : Public Structural Defects Dataset (563 train / 87 val / 93 test, 1024x1024, GT clutter masks)
"""
from __future__ import annotations

import argparse
import csv
import gc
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
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pathlib import Path as _Path
import sys as _sys
_SRC_DIR = _Path(__file__).resolve().parents[1]
for _sub in (_SRC_DIR, _SRC_DIR / 'stage1_macro_prior', _SRC_DIR / 'stage2_hetero_cascade', _SRC_DIR / 'stage3_geology', _SRC_DIR / 'benchmarks'):
    if str(_sub) not in _sys.path:
        _sys.path.insert(0, str(_sub))
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _SRC_DIR.parent

from cascade_v4 import apply_tunnel_photometric_aug, compute_clahe_luminance  # noqa: E402
from dualscale_v3 import (  # noqa: E402
    FastDualScaleLoss,
    _gaussian_weight_2d,
    canonical_resize_size,
    fast_signed_distance_map,
    letterbox_array,
    seed_all,
    unletterbox_prob,
)
from train_stage2_cascade import (  # noqa: E402
    ModelEMA,
    build_llrd_param_groups,
)
from benchmark_metrics import evaluate_probability_maps  # noqa: E402
from sota_models import (  # noqa: E402
    SOURCE_DEFAULT,
    build_cacie_model,
    count_params_m,
)

OPEN_BENCH_ROOT = Path(os.environ.get("TUNNEL_BENCH_DATA_ROOT", str(PROJECT_ROOT / "data/open_benchmarks")))
TUNNEL_PREPARED = Path(os.environ.get("TUNNEL_FACE_MANIFEST_DIR", str(PROJECT_ROOT / "data/tunnel_face_manifests")))
CACIE_OUT_ROOT = Path(os.environ.get("TUNNEL_BENCH_OUT_ROOT", str(PROJECT_ROOT / "outputs/benchmarks")))
CLIPSEG_SOURCE: str | Path | None = None
SAM2_CHECKPOINT: str | Path | None = None


# =============================================================================
# Memory-Safe On-Demand Loaders
# =============================================================================
def read_photo_rgb(ph: dict) -> np.ndarray:
    with Image.open(ph["image_path"]) as im:
        try:
            im.seek(0)
        except EOFError:
            pass
        return np.array(im.convert("RGB"), copy=True)


def read_photo_mask(ph: dict) -> np.ndarray:
    return (np.array(Image.open(ph["mask_path"]).convert("L"), copy=True) > 127).astype(np.uint8)


def read_photo_priors(ph: dict, max_long: int = 256) -> np.ndarray | None:
    pp = ph.get("prior_path", "")
    if not pp or not Path(pp).is_file():
        return None
    with np.load(pp, allow_pickle=False) as z:
        pri = z["priors"].astype(np.float32)  # [5, Hc, Wc]
    if max_long > 0:
        _, h, w = pri.shape
        cw, ch = canonical_resize_size(w, h, max_long)
        if (cw, ch) != (w, h):
            pri = np.stack([cv2.resize(pri[k], (cw, ch), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
    return pri.astype(np.float16)


def read_s2ds_clutter(ph: dict) -> dict[str, np.ndarray] | None:
    mp = ph.get("multiclass_mask_path", "")
    if not mp or not Path(mp).is_file():
        return None
    lbl = np.array(Image.open(mp), copy=True)
    if lbl.ndim == 3:
        lbl = lbl[:, :, 0]
    return {
        "spalling": (lbl == 2),
        "corrosion": (lbl == 3),
        "efflorescence": (lbl == 4),
        "vegetation": (lbl == 5),
        "control_point": (lbl == 6),
        "all_defects_clutter": (lbl >= 2),
        "all_non_crack": (lbl != 1),
    }


def _load_manifest_records(manifest_csv: Path) -> list[dict]:
    records: list[dict] = []
    with manifest_csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            with Image.open(r["image_path"]) as im:
                ow, oh = im.size
            records.append({
                "source_id": r["sample_id"],
                "source_project": r.get("source_project", "default"),
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
                "prior_path": r.get("prior_path", "").strip(),
                "multiclass_mask_path": r.get("multiclass_mask_path", "").strip(),
                "orig_w": int(ow),
                "orig_h": int(oh),
            })
    return records


# =============================================================================
# Memory-Safe Whole-Image Dataset (Compact uint8 + float16 priors, on-the-fly CLAHE & SDM)
# =============================================================================
class CompactWholeDataset(Dataset):
    """Whole-image letterbox dataset keeping RAM < 2 GB even on 563x1024 S2DS."""

    def __init__(
        self,
        photos: list[dict],
        *,
        samples_per_photo: int = 2,
        whole_size: int = 1024,
        prior_dropout_p: float = 0.20,
        seed: int = 42,
    ):
        self.samples_per_photo = int(samples_per_photo)
        self.whole_size = int(whole_size)
        self.prior_dropout_p = float(prior_dropout_p)
        self.seed = int(seed)
        self.epoch = 0
        self.items: list[dict] = []

        p_sz = min(256, whole_size)
        for p in photos:
            rgb_orig = read_photo_rgb(p)
            mask_orig = read_photo_mask(p)
            pri_orig = read_photo_priors(p, max_long=p_sz)

            rgb_g, val_g, _ = letterbox_array(rgb_orig, whole_size, cv2.INTER_AREA, is_mask=False)
            mask_g, _, _ = letterbox_array(mask_orig.astype(np.float32), whole_size, cv2.INTER_AREA, is_mask=True)
            if pri_orig is not None:
                pri_s = np.stack([letterbox_array(pri_orig[k].astype(np.float32), p_sz, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0).astype(np.float16)
            else:
                pri_s = np.zeros((5, p_sz, p_sz), dtype=np.float16)

            self.items.append({
                "source_id": p["source_id"],
                "rgb_g": rgb_g,                               # uint8 [S, S, 3]
                "mask_g": (mask_g > 0.5).astype(np.uint8),    # uint8 [S, S]
                "val_g": (val_g > 0.5).astype(np.uint8),      # uint8 [S, S]
                "pri_s": pri_s,                               # float16 [5, 256, 256]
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

        sz = self.whole_size
        rgb_np = item["rgb_g"]
        mask_np = item["mask_g"].astype(np.float32)
        val_np = item["val_g"].astype(np.float32)
        pri_np = np.stack([cv2.resize(item["pri_s"][k].astype(np.float32), (sz, sz), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)

        if rng.random() < 0.60:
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
            pri_np = np.stack([cv2.warpAffine(pri_np[k], M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for k in range(5)], axis=0)

        phi_np = fast_signed_distance_map(mask_np, val_np)
        rgb = self._flip_rot(torch.from_numpy(np.ascontiguousarray(rgb_np)).permute(2, 0, 1).float().div_(255.0), fh, fv, k90)
        mask = self._flip_rot(torch.from_numpy(np.ascontiguousarray(mask_np)[None]).float(), fh, fv, k90)
        val = self._flip_rot(torch.from_numpy(np.ascontiguousarray(val_np)[None]).float(), fh, fv, k90)
        phi = self._flip_rot(torch.from_numpy(np.ascontiguousarray(phi_np)[None]).float(), fh, fv, k90)
        pri = self._flip_rot(torch.from_numpy(np.ascontiguousarray(pri_np)).float(), fh, fv, k90)

        rgb, clahe = apply_tunnel_photometric_aug(rgb, None, rng)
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
# Memory-Safe Local Tile Dataset (Compact uint8 RGB/mask + float16 256px priors)
# =============================================================================
class GenericLocalCrackDataset(Dataset):
    """Unified multi-scale local crop dataset with physically consistent CLAHE, prior dropout,
    anti-copy Stage-II-A global degradation (cutouts + synthetic FP streaks), and balanced hard-negative sampling."""

    def __init__(
        self,
        photos: list[dict],
        *,
        crop_size: int = 512,
        canon_max_long: int = 1536,
        samples_per_pos: int = 6,
        samples_per_neg: int = 2,
        global_probs: dict[str, np.ndarray] | None = None,
        prior_dropout_p: float = 0.20,
        global_dropout_p: float = 0.30,
        seed: int = 42,
    ):
        self.crop_size = int(crop_size)
        self.prior_dropout_p = float(prior_dropout_p)
        self.global_dropout_p = float(global_dropout_p)
        self.seed = int(seed)
        self.epoch = 0

        self.items: list[dict] = []
        self.index_map: list[int] = []

        for p in photos:
            rgb_orig = read_photo_rgb(p)
            mask_orig = read_photo_mask(p)
            pri_s = read_photo_priors(p, max_long=256)

            oh, ow = rgb_orig.shape[:2]
            cw, ch = canonical_resize_size(ow, oh, canon_max_long)
            rgb_c = rgb_orig if (cw, ch) == (ow, oh) else cv2.resize(rgb_orig, (cw, ch), interpolation=cv2.INTER_AREA)
            if (cw, ch) == (ow, oh):
                mask_c = mask_orig
            else:
                m_f = cv2.resize(mask_orig.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
                mask_c = (m_f > 0.15).astype(np.uint8)

            pg_u8 = None
            if global_probs is not None and p["source_id"] in global_probs:
                pg_raw = global_probs[p["source_id"]]
                # Store compactly as uint8 at <=512 long edge (saves 4-8x RAM)
                gw, gh = canonical_resize_size(cw, ch, 512)
                pg_r = pg_raw if pg_raw.shape == (gh, gw) else cv2.resize(pg_raw, (gw, gh), interpolation=cv2.INTER_LINEAR)
                pg_u8 = np.clip(np.round(pg_r * 255.0), 0, 255).astype(np.uint8)

            ys, xs = np.nonzero(mask_c > 0)
            has_fg = bool(xs.size > 0)
            if xs.size > 6000:
                step = xs.size // 6000
                ys, xs = ys[::step], xs[::step]

            item_idx = len(self.items)
            self.items.append({
                "source_id": p["source_id"],
                "rgb_c": rgb_c,             # uint8 [ch, cw, 3]
                "mask_c": mask_c,           # uint8 [ch, cw]
                "pri_s": pri_s,             # float16 [5, ph, pw] or None
                "pg_u8": pg_u8,             # uint8 [gh, gw] or None
                "has_fg": has_fg,
                "fg_ys": ys.astype(np.int32),
                "fg_xs": xs.astype(np.int32),
            })
            reps = samples_per_pos if has_fg else samples_per_neg
            self.index_map.extend([item_idx] * max(1, reps))

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.index_map)

    @staticmethod
    def _crop_scaled(arr: np.ndarray, ch: int, cw: int, y0: int, y1: int, x0: int, x1: int, out_sz: int) -> np.ndarray:
        """Sub-pixel crop from a lower-resolution 2D/3D spatial map corresponding to [y0:y1, x0:x1] on (ch, cw)."""
        if arr.ndim == 2:
            sh, sw = arr.shape
            sy0 = int(np.floor(y0 * sh / ch))
            sy1 = max(sy0 + 1, int(np.ceil(y1 * sh / ch)))
            sx0 = int(np.floor(x0 * sw / cw))
            sx1 = max(sx0 + 1, int(np.ceil(x1 * sw / cw)))
            sub = arr[sy0:min(sh, sy1), sx0:min(sw, sx1)].astype(np.float32)
            return cv2.resize(sub, (out_sz, out_sz), interpolation=cv2.INTER_LINEAR)
        c, sh, sw = arr.shape
        sy0 = int(np.floor(y0 * sh / ch))
        sy1 = max(sy0 + 1, int(np.ceil(y1 * sh / ch)))
        sx0 = int(np.floor(x0 * sw / cw))
        sx1 = max(sx0 + 1, int(np.ceil(x1 * sw / cw)))
        sub = arr[:, sy0:min(sh, sy1), sx0:min(sw, sx1)].astype(np.float32)
        return np.stack([cv2.resize(sub[k], (out_sz, out_sz), interpolation=cv2.INTER_LINEAR) for k in range(c)], axis=0)

    @staticmethod
    def _degrade_global_prob(pg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        h, w = pg.shape
        out = pg.copy()
        dx = int(rng.integers(-10, 11))
        dy = int(rng.integers(-10, 11))
        if dx != 0 or dy != 0:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        if rng.random() < 0.70:
            k = int(rng.choice([3, 5, 7]))
            out = cv2.GaussianBlur(out, (k, k), 0)
        gamma = float(rng.uniform(0.65, 1.75))
        scale = float(rng.uniform(0.55, 1.05))
        out = np.clip(np.power(np.clip(out, 0.0, 1.0), gamma) * scale, 0.0, 1.0)
        for _ in range(int(rng.integers(1, 4))):
            rh = int(rng.integers(max(24, h // 10), max(32, h // 3)))
            rw = int(rng.integers(max(24, w // 10), max(32, w // 3)))
            ry0 = int(rng.integers(0, max(1, h - rh)))
            rx0 = int(rng.integers(0, max(1, w - rw)))
            out[ry0:ry0 + rh, rx0:rx0 + rw] *= float(rng.uniform(0.0, 0.2))
        if rng.random() < 0.50:
            for _ in range(int(rng.integers(1, 4))):
                x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
                ang = float(rng.uniform(0, 2.0 * math.pi))
                length = float(rng.uniform(24.0, min(110.0, max(32.0, min(h, w) * 0.35))))
                x2 = int(np.clip(x1 + math.cos(ang) * length, 0, w - 1))
                y2 = int(np.clip(y1 + math.sin(ang) * length, 0, h - 1))
                thick = int(rng.integers(3, 11))
                val = float(rng.uniform(0.35, 0.85))
                streak = np.zeros_like(out)
                cv2.line(streak, (x1, y1), (x2, y2), val, thickness=thick, lineType=cv2.LINE_AA)
                streak = cv2.GaussianBlur(streak, (5, 5), 0)
                out = np.maximum(out, streak)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[self.index_map[idx]]
        rng = np.random.default_rng(self.seed * 100003 + self.epoch * 9973 + idx)
        rgb_c, mask_c, pri_s, pg_u8 = item["rgb_c"], item["mask_c"], item["pri_s"], item["pg_u8"]
        ch, cw = rgb_c.shape[:2]
        cs = self.crop_size

        scale = float(rng.uniform(0.75, 1.25)) if rng.random() < 0.75 else 1.0
        win = max(64, int(round(cs * scale)))
        win = min(win, max(ch, cw))

        if item["has_fg"] and rng.random() < 0.72:
            pick = int(rng.integers(0, item["fg_xs"].size))
            cy, cx = int(item["fg_ys"][pick]), int(item["fg_xs"][pick])
            cy += int(rng.integers(-win // 3, win // 3 + 1))
            cx += int(rng.integers(-win // 3, win // 3 + 1))
            y0 = int(np.clip(cy - win // 2, 0, max(0, ch - win)))
            x0 = int(np.clip(cx - win // 2, 0, max(0, cw - win)))
        else:
            y0 = int(rng.integers(0, max(1, ch - win + 1))) if ch > win else 0
            x0 = int(rng.integers(0, max(1, cw - win + 1))) if cw > win else 0

        y1, x1 = min(ch, y0 + win), min(cw, x0 + win)
        rc = rgb_c[y0:y1, x0:x1]
        mc = mask_c[y0:y1, x0:x1]
        vc = np.ones((y1 - y0, x1 - x0), dtype=np.float32)

        ph_pad = max(0, win - rc.shape[0])
        pw_pad = max(0, win - rc.shape[1])
        if ph_pad > 0 or pw_pad > 0:
            rc = cv2.copyMakeBorder(rc, 0, ph_pad, 0, pw_pad, cv2.BORDER_CONSTANT, value=0)
            mc = cv2.copyMakeBorder(mc, 0, ph_pad, 0, pw_pad, cv2.BORDER_CONSTANT, value=0)
            vc = cv2.copyMakeBorder(vc, 0, ph_pad, 0, pw_pad, cv2.BORDER_CONSTANT, value=0.0)

        if rc.shape[0] != cs or rc.shape[1] != cs:
            rc = cv2.resize(rc, (cs, cs), interpolation=cv2.INTER_LINEAR)
            mc = (cv2.resize(mc.astype(np.float32), (cs, cs), interpolation=cv2.INTER_AREA) > 0.15).astype(np.float32)
            vc = (cv2.resize(vc, (cs, cs), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
        else:
            mc = mc.astype(np.float32)

        pc = self._crop_scaled(pri_s, ch, cw, y0, y1, x0, x1, cs) if pri_s is not None else np.zeros((5, cs, cs), dtype=np.float32)
        if pg_u8 is not None:
            gc = self._crop_scaled(pg_u8, ch, cw, y0, y1, x0, x1, cs) / 255.0
        else:
            gc = np.zeros((cs, cs), dtype=np.float32)
        pc = pc * vc[None]
        gc = gc * vc

        if rng.random() < 0.5:
            rc, mc, vc, gc = np.fliplr(rc), np.fliplr(mc), np.fliplr(vc), np.fliplr(gc)
            pc = pc[:, :, ::-1]
        if rng.random() < 0.5:
            rc, mc, vc, gc = np.flipud(rc), np.flipud(mc), np.flipud(vc), np.flipud(gc)
            pc = pc[:, ::-1, :]
        k90 = int(rng.integers(4))
        if k90:
            rc = np.rot90(rc, k90)
            mc = np.rot90(mc, k90)
            vc = np.rot90(vc, k90)
            gc = np.rot90(gc, k90)
            pc = np.rot90(pc, k90, axes=(1, 2))

        rc, mc, vc, gc, pc = (
            np.ascontiguousarray(rc),
            np.ascontiguousarray(mc),
            np.ascontiguousarray(vc),
            np.ascontiguousarray(gc),
            np.ascontiguousarray(pc),
        )
        phi = fast_signed_distance_map(mc, vc)
        rgb_t = torch.from_numpy(rc).permute(2, 0, 1).float().div_(255.0)
        rgb_t, clahe_t = apply_tunnel_photometric_aug(rgb_t, None, rng)
        val_t = torch.from_numpy(vc[None]).float()
        rgb_t = rgb_t * val_t
        clahe_t = clahe_t * val_t

        pri_t = torch.from_numpy(pc).float()
        r_pd = rng.random()
        if r_pd < self.prior_dropout_p * 0.5:
            pri_t = pri_t.clone()
            pri_t[4] = pri_t[4] * float(rng.uniform(0.0, 0.35))
        elif r_pd < self.prior_dropout_p:
            pri_t = torch.zeros_like(pri_t)

        if pg_u8 is not None:
            if rng.random() < self.global_dropout_p:
                gc = np.zeros_like(gc)
            else:
                gc = self._degrade_global_prob(gc, rng)
        pg_t = torch.from_numpy(gc[None]).float()

        return {
            "rgb": rgb_t,
            "clahe": clahe_t,
            "mask": torch.from_numpy(mc[None]).float(),
            "valid": val_t,
            "phi": torch.from_numpy(phi[None]).float(),
            "prior": pri_t,
            "p_global": pg_t,
        }


# =============================================================================
# Memory-Safe Streaming Inference & Evaluation
# =============================================================================
def _tta_ops(tta_mode: str) -> list[tuple[bool, bool, int]]:
    if tta_mode == "none":
        return [(False, False, 0)]
    if tta_mode == "flip4":
        return [(False, False, 0), (True, False, 0), (False, True, 0), (True, True, 0)]
    return [
        (False, False, 0), (True, False, 0), (False, True, 0), (True, True, 0),
        (False, False, 1), (True, False, 1), (False, True, 1), (True, True, 1),
    ]


@torch.inference_mode()
def predict_single_photo(
    model: nn.Module,
    ph: dict,
    device: torch.device,
    *,
    canon_max_long: int = 1536,
    whole_size: int = 1024,
    crop_size: int = 512,
    stride: int = 256,
    tta_mode: str = "d4",
    global_prob: np.ndarray | None = None,
    tile_batch_size: int = 8,
    return_canonical: bool = False,
) -> np.ndarray:
    """Predict crack probability map for one photo; streams RGB & priors lazily from disk."""
    model.eval()
    rgb_orig = ph["rgb_orig"] if "rgb_orig" in ph else read_photo_rgb(ph)
    pri_orig = ph["priors_orig"] if "priors_orig" in ph else read_photo_priors(ph, max_long=512)
    oh, ow = rgb_orig.shape[:2]
    ops = _tta_ops(tta_mode)

    if getattr(model, "is_whole", False):
        rgb_w, _, _ = letterbox_array(rgb_orig, whole_size, cv2.INTER_AREA, is_mask=False)
        cl_w = compute_clahe_luminance(rgb_w)
        if pri_orig is not None:
            pr_w = np.stack([letterbox_array(pri_orig[k].astype(np.float32), whole_size, cv2.INTER_LINEAR)[0] for k in range(5)], axis=0)
        else:
            pr_w = np.zeros((5, whole_size, whole_size), dtype=np.float32)

        rt = torch.from_numpy(rgb_w).permute(2, 0, 1).float().div_(255.0)[None].to(device)
        clt = torch.from_numpy(cl_w[None, None]).float().to(device)
        pt = torch.from_numpy(pr_w).float()[None].to(device)
        acc = np.zeros((whole_size, whole_size), dtype=np.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for fh, fv, k90 in ops:
                r_i, c_i, p_i = rt, clt, pt
                if fh:
                    r_i, c_i, p_i = r_i.flip(-1), c_i.flip(-1), p_i.flip(-1)
                if fv:
                    r_i, c_i, p_i = r_i.flip(-2), c_i.flip(-2), p_i.flip(-2)
                if k90:
                    r_i, c_i, p_i = torch.rot90(r_i, k90, (-2, -1)), torch.rot90(c_i, k90, (-2, -1)), torch.rot90(p_i, k90, (-2, -1))
                pr = model(r_i, p_i, c_i).float().sigmoid()
                if k90:
                    pr = torch.rot90(pr, -k90, (-2, -1))
                if fv:
                    pr = pr.flip(-2)
                if fh:
                    pr = pr.flip(-1)
                acc += pr[0, 0].cpu().numpy()
        tw, th = canonical_resize_size(ow, oh, canon_max_long) if return_canonical else (ow, oh)
        return np.clip(unletterbox_prob(acc / len(ops), tw, th, whole_size), 0.0, 1.0).astype(np.float32)

    cw, ch = canonical_resize_size(ow, oh, canon_max_long)
    rgb_c = rgb_orig if (cw, ch) == (ow, oh) else cv2.resize(rgb_orig, (cw, ch), interpolation=cv2.INTER_AREA)
    cl_c = compute_clahe_luminance(rgb_c)
    if pri_orig is not None:
        pr_c = np.stack([cv2.resize(pri_orig[k].astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
    else:
        pr_c = np.zeros((5, ch, cw), dtype=np.float32)
    pg_c = None
    use_g = bool(getattr(model, "use_global_cond", False))
    if use_g:
        if global_prob is None:
            pg_c = np.zeros((ch, cw), dtype=np.float32)
        else:
            pg_c = global_prob if global_prob.shape == (ch, cw) else cv2.resize(global_prob, (cw, ch), interpolation=cv2.INTER_LINEAR)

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
            r_l, c_l, p_l, g_l = [], [], [], []
            for y0, x0 in bcoords:
                y1, x1 = y0 + cs, x0 + cs
                rc = rgb_c[y0:y1, x0:x1]
                cc = cl_c[y0:y1, x0:x1]
                pc = pr_c[:, y0:y1, x0:x1]
                gc = pg_c[y0:y1, x0:x1] if use_g else None
                if cs != crop_size:
                    rc = cv2.resize(rc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                    cc = cv2.resize(cc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                    pc = np.stack([cv2.resize(pc[k], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR) for k in range(5)], axis=0)
                    if gc is not None:
                        gc = cv2.resize(gc, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
                r_l.append(torch.from_numpy(rc).permute(2, 0, 1).float().div_(255.0))
                c_l.append(torch.from_numpy(cc[None]).float())
                p_l.append(torch.from_numpy(pc).float())
                if gc is not None:
                    g_l.append(torch.from_numpy(gc[None]).float())

            rt = torch.stack(r_l, dim=0).to(device)
            clt = torch.stack(c_l, dim=0).to(device)
            pt = torch.stack(p_l, dim=0).to(device)
            pgt = torch.stack(g_l, dim=0).to(device) if use_g else None
            p_acc = np.zeros((rt.shape[0], crop_size, crop_size), dtype=np.float32)

            for fh, fv, k90 in ops:
                r_i, c_i, p_i, g_i = rt, clt, pt, pgt
                if fh:
                    r_i, c_i, p_i = r_i.flip(-1), c_i.flip(-1), p_i.flip(-1)
                    if g_i is not None:
                        g_i = g_i.flip(-1)
                if fv:
                    r_i, c_i, p_i = r_i.flip(-2), c_i.flip(-2), p_i.flip(-2)
                    if g_i is not None:
                        g_i = g_i.flip(-2)
                if k90:
                    r_i, c_i, p_i = torch.rot90(r_i, k90, (-2, -1)), torch.rot90(c_i, k90, (-2, -1)), torch.rot90(p_i, k90, (-2, -1))
                    if g_i is not None:
                        g_i = torch.rot90(g_i, k90, (-2, -1))
                pr = model(r_i, p_i, c_i, g_i).float().sigmoid()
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
    if return_canonical:
        return np.clip(canon_p, 0.0, 1.0).astype(np.float32)
    native = canon_p if (cw, ch) == (ow, oh) else cv2.resize(canon_p, (ow, oh), interpolation=cv2.INTER_LINEAR)
    return np.clip(native, 0.0, 1.0).astype(np.float32)


def predict_split_compact(
    model: nn.Module,
    photos: list[dict],
    device: torch.device,
    *,
    canon_max_long: int,
    whole_size: int,
    crop_size: int,
    stride: int,
    tta_mode: str = "d4",
    global_probs: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Predict split and store probabilities compactly as uint8 [0..255] at <=canon_max_long (saves >16x RAM on 50MP)."""
    out = {}
    for ph in photos:
        sid = ph["source_id"]
        gp = global_probs.get(sid) if global_probs is not None else None
        p = predict_single_photo(
            model, ph, device,
            canon_max_long=canon_max_long, whole_size=whole_size,
            crop_size=crop_size, stride=stride, tta_mode=tta_mode,
            global_prob=gp, return_canonical=True,
        )
        out[sid] = np.clip(np.round(p * 255.0), 0, 255).astype(np.uint8)
    return out


def eval_compact_probs_native(
    probs_u8: dict[str, np.ndarray],
    photos: list[dict],
    *,
    threshold: float = 0.50,
    wg: float = 0.0,
    stage1_probs: dict[str, np.ndarray] | None = None,
    compute_sweep: bool = True,
    compute_cl: bool = True,
    use_gt_clutter: bool = False,
) -> tuple[dict, list[dict]]:
    """Stream-evaluate probabilities at 100% native resolution (one image at a time -> <500 MB RAM even on 50MP!)."""
    all_rows: list[dict] = []
    tot_tp = tot_fp = tot_fn = tot_tn = 0
    cl_mp_sum = cl_mt_sum = cl_pred_sum = cl_gt_sum = 0.0
    nr_fp_tot = nr_px_tot = 0
    gt_clutter_fp: dict[str, int] = {}
    gt_clutter_px: dict[str, int] = {}

    from benchmark_metrics import SWEEP_THRESHOLDS, _bin_counts, _metrics_from_counts
    from skimage.morphology import skeletonize
    import stitched_metrics_v2 as sm

    n_thr = len(SWEEP_THRESHOLDS)
    sweep_tp = np.zeros(n_thr, dtype=np.int64)
    sweep_fp = np.zeros(n_thr, dtype=np.int64)
    sweep_fn = np.zeros(n_thr, dtype=np.int64)
    ois_list: list[float] = []
    aiu_list: list[float] = []

    for ph in photos:
        sid = ph["source_id"]
        gt = read_photo_mask(ph) > 0
        oh, ow = gt.shape
        p_c = probs_u8[sid].astype(np.float32) / 255.0
        prob = p_c if p_c.shape == (oh, ow) else cv2.resize(p_c, (ow, oh), interpolation=cv2.INTER_LINEAR)
        if wg > 0.0 and stage1_probs is not None and sid in stage1_probs:
            sg = stage1_probs[sid]
            sg_n = sg if sg.shape == (oh, ow) else cv2.resize(sg, (ow, oh), interpolation=cv2.INTER_LINEAR)
            prob = (1.0 - wg) * prob + wg * sg_n

        pred_b = prob >= float(threshold)
        tp, fp, fn, tn = _bin_counts(pred_b, gt)
        tot_tp += tp; tot_fp += fp; tot_fn += fn; tot_tn += tn
        m = _metrics_from_counts(tp, fp, fn, tn)

        cl_f1 = None
        if compute_cl:
            if np.any(gt) or np.any(pred_b):
                # Cap skeletonize grid at 2048 long edge ONLY for 50MP GeoCrack speed (keep 100% native for <=4096)
                if max(oh, ow) > 4096:
                    sw, sh = canonical_resize_size(ow, oh, 2048)
                    pb_s = cv2.resize(pred_b.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
                    gt_s = cv2.resize(gt.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
                else:
                    pb_s, gt_s = pred_b, gt
                sk_p = skeletonize(pb_s) if np.any(pb_s) else np.zeros_like(pb_s, dtype=bool)
                sk_g = skeletonize(gt_s) if np.any(gt_s) else np.zeros_like(gt_s, dtype=bool)
                cl_s, _ = sm.centerlines_from_skeletons(sk_p, sk_g)
                m10 = cl_s["matches"]["1.0pct_diag"]
                cl_f1 = float(m10["f1"]) if m10["f1"] is not None else 0.0
                cl_mp_sum += float(m10["pred_hits"])
                cl_mt_sum += float(m10["truth_hits"])
                cl_pred_sum += float(np.count_nonzero(sk_p))
                cl_gt_sum += float(np.count_nonzero(sk_g))
            else:
                cl_f1 = 1.0

        nr_fp = nr_px = 0
        pri = read_photo_priors(ph, max_long=512)
        if pri is not None and float(np.max(pri[4])) > 0.0:
            p5 = cv2.resize(pri[4].astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR)
            nr_mask = (p5 < 0.50) & (~gt)
            nr_px = int(np.count_nonzero(nr_mask))
            nr_fp = int(np.count_nonzero(pred_b & nr_mask))
            nr_fp_tot += nr_fp
            nr_px_tot += nr_px

        row_clutter = {}
        if use_gt_clutter:
            cm_dict = read_s2ds_clutter(ph)
            if cm_dict:
                for cname, cmask in cm_dict.items():
                    vc = cmask & (~gt)
                    cpx = int(np.count_nonzero(vc))
                    cfp = int(np.count_nonzero(pred_b & vc))
                    gt_clutter_px[cname] = gt_clutter_px.get(cname, 0) + cpx
                    gt_clutter_fp[cname] = gt_clutter_fp.get(cname, 0) + cfp
                    row_clutter[f"fp_permille_{cname}"] = (1000.0 * cfp / cpx) if cpx > 0 else None

        if compute_sweep:
            # Fast exact-distribution threshold histogram (1 pass instead of 19 full-res 50MP masks!)
            q_bins = np.clip(np.floor(prob * 20.0).astype(np.int32), 0, 20)
            fg_hist = np.bincount(q_bins[gt], minlength=21)
            bg_hist = np.bincount(q_bins[~gt], minlength=21)
            # Cumulative sums from bin k..20 give pixels with prob >= k*0.05
            tp_cum = np.cumsum(fg_hist[::-1])[::-1][1:20]  # bins 1..19 => thr 0.05..0.95
            fp_cum = np.cumsum(bg_hist[::-1])[::-1][1:20]
            fn_cum = int(np.count_nonzero(gt)) - tp_cum
            sweep_tp += tp_cum
            sweep_fp += fp_cum
            sweep_fn += fn_cum
            denom_f1 = 2 * tp_cum + fp_cum + fn_cum
            f1_vec = np.where(denom_f1 > 0, 2.0 * tp_cum / np.maximum(1, denom_f1), 1.0)
            ois_list.append(float(np.max(f1_vec)))
            if np.any(gt):
                denom_iou = tp_cum + fp_cum + fn_cum
                aiu_list.append(float(np.mean(np.where(denom_iou > 0, tp_cum / np.maximum(1, denom_iou), 0.0))))

        all_rows.append({
            "source_id": sid,
            "source_project": ph.get("source_project", ""),
            "has_gt_crack": int(np.any(gt)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            **m,
            "cl_1_0": cl_f1,
            "nonrock_fp_permille": (1000.0 * nr_fp / nr_px) if nr_px > 0 else None,
            **row_clutter,
        })

    micro = _metrics_from_counts(tot_tp, tot_fp, tot_fn, tot_tn)
    pos_rows = [r for r in all_rows if r["has_gt_crack"] == 1]
    summary = {
        "n_images": len(all_rows),
        "n_crack_images": len(pos_rows),
        "threshold": float(threshold),
        "macro_miou": float(np.mean([r["miou"] for r in all_rows])),
        "micro_miou": float(micro["miou"]),
        "macro_fg_iou": float(np.mean([r["fg_iou"] for r in all_rows])),
        "micro_fg_iou": float(micro["fg_iou"]),
        "pos_macro_fg_iou": float(np.mean([r["fg_iou"] for r in pos_rows])) if pos_rows else 0.0,
        "macro_f1": float(np.mean([r["f1"] for r in all_rows])),
        "micro_f1": float(micro["f1"]),
        "pos_macro_f1": float(np.mean([r["f1"] for r in pos_rows])) if pos_rows else 0.0,
        "micro_precision": float(micro["precision"]),
        "micro_recall": float(micro["recall"]),
        "nonrock_fp_permille": (1000.0 * nr_fp_tot / nr_px_tot) if nr_px_tot > 0 else None,
    }
    if compute_cl:
        cl_vals = [r["cl_1_0"] for r in all_rows if r["cl_1_0"] is not None]
        pos_cl = [r["cl_1_0"] for r in pos_rows if r["cl_1_0"] is not None]
        cp = (cl_mp_sum / cl_pred_sum) if cl_pred_sum > 0 else 0.0
        cr = (cl_mt_sum / cl_gt_sum) if cl_gt_sum > 0 else 0.0
        summary["macro_cl_1_0"] = float(np.mean(cl_vals)) if cl_vals else 0.0
        summary["pos_macro_cl_1_0"] = float(np.mean(pos_cl)) if pos_cl else 0.0
        summary["micro_cl_1_0"] = float(2.0 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
    if compute_sweep:
        ods_v = np.where((2 * sweep_tp + sweep_fp + sweep_fn) > 0, 2.0 * sweep_tp / np.maximum(1, 2 * sweep_tp + sweep_fp + sweep_fn), 0.0)
        bi = int(np.argmax(ods_v))
        summary["ods_f1"] = float(ods_v[bi])
        summary["ods_thr"] = float(SWEEP_THRESHOLDS[bi])
        summary["ois_f1"] = float(np.mean(ois_list)) if ois_list else 0.0
        summary["aiu"] = float(np.mean(aiu_list)) if aiu_list else 0.0
    if gt_clutter_px:
        summary["gt_clutter_fp_permille"] = {
            k: round(1000.0 * gt_clutter_fp[k] / v, 4) if v > 0 else None
            for k, v in sorted(gt_clutter_px.items())
        }
    return summary, all_rows


# =============================================================================
# Benchmark Loaders
# =============================================================================
def prepare_deepcrack_manifests() -> Path:
    # If prepare_open_benchmarks.py already built manifests, reuse them directly.
    dc_root = OPEN_BENCH_ROOT / "DeepCrack"
    out_dir = CACIE_OUT_ROOT / "manifests/deepcrack"
    if (out_dir / "manifest_test.csv").is_file():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_imgs = sorted((dc_root / "train_img").glob("*"))
    groups: dict[str, list[Path]] = {}
    for p in train_imgs:
        groups.setdefault(p.stem.split("-")[0], []).append(p)
    grp_keys = sorted(groups.keys())
    random.Random(42).shuffle(grp_keys)
    val_imgs, tr_imgs = [], []
    for gk in grp_keys:
        (val_imgs if len(val_imgs) < 30 else tr_imgs).extend(groups[gk])
    test_imgs = sorted((dc_root / "test_img").glob("*"))
    for sp, imgs, ldir in (("train", sorted(tr_imgs), dc_root / "train_lab"),
                           ("val", sorted(val_imgs), dc_root / "train_lab"),
                           ("test", test_imgs, dc_root / "test_lab")):
        with (out_dir / f"manifest_{sp}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "source_project", "image_path", "mask_path", "prior_path"])
            for ip in imgs:
                w.writerow([ip.stem, "DeepCrack", str(ip), str(ldir / f"{ip.stem}.png"), ""])
    return out_dir


def load_benchmark_data(benchmark: str) -> tuple[list[dict], list[dict], list[dict], dict]:
    if benchmark == "tunnel_face":
        tr = _load_manifest_records(TUNNEL_PREPARED / "manifest_train.csv")
        va = _load_manifest_records(TUNNEL_PREPARED / "manifest_val.csv")
        te = _load_manifest_records(TUNNEL_PREPARED / "manifest_test.csv")
        cfg = dict(
            canon_max_long=1536, whole_size=1024, crop_size=512, stride=256,
            epochs=55, whole_epochs=55, batch_size=2, grad_accum=2,
            samples_per_pos=6, samples_per_neg=6, whole_samples_per_photo=2,
            pos_weight=3.0, sdm_weight=0.15, clipseg_prompt="rock crack and fracture line",
            use_vlm=True, use_gt_clutter=False,
        )
        return tr, va, te, cfg

    if benchmark == "deepcrack":
        mdir = prepare_deepcrack_manifests()
        tr = _load_manifest_records(mdir / "manifest_train.csv")
        va = _load_manifest_records(mdir / "manifest_val.csv")
        te = _load_manifest_records(mdir / "manifest_test.csv")
        cfg = dict(
            canon_max_long=640, whole_size=512, crop_size=384, stride=160,
            epochs=45, whole_epochs=45, batch_size=4, grad_accum=2,
            samples_per_pos=2, samples_per_neg=1, whole_samples_per_photo=1,
            pos_weight=3.0, sdm_weight=0.15, clipseg_prompt="surface crack line",
            use_vlm=False, use_gt_clutter=False,
        )
        return tr, va, te, cfg

    if benchmark in ("geocrack", "s2ds"):
        mdir = CACIE_OUT_ROOT / f"manifests/{benchmark}"
        if not (mdir / "manifest_test.csv").is_file():
            raise FileNotFoundError(f"Missing manifests at {mdir}; run prepare_open_benchmarks.py first.")
        tr = _load_manifest_records(mdir / "manifest_train.csv")
        va = _load_manifest_records(mdir / "manifest_val.csv")
        te = _load_manifest_records(mdir / "manifest_test.csv")
        if benchmark == "geocrack":
            cfg = dict(
                canon_max_long=1536, whole_size=1024, crop_size=512, stride=256,
                epochs=55, whole_epochs=55, batch_size=2, grad_accum=2,
                samples_per_pos=8, samples_per_neg=4, whole_samples_per_photo=2,
                pos_weight=3.0, sdm_weight=0.15, clipseg_prompt="rock outcrop fracture line",
                use_vlm=True, use_gt_clutter=False,
            )
        else:  # s2ds (563 train / 87 val / 93 test, 1024x1024, 7-class GT clutter)
            cfg = dict(
                canon_max_long=1024, whole_size=1024, crop_size=512, stride=256,
                epochs=35, whole_epochs=25, batch_size=4, grad_accum=2,
                samples_per_pos=3, samples_per_neg=1, whole_samples_per_photo=1,
                pos_weight=4.0, sdm_weight=0.15, clipseg_prompt="concrete surface crack",
                use_vlm=True, use_gt_clutter=True,
            )
        return tr, va, te, cfg

    raise ValueError(f"Unknown benchmark: {benchmark!r}")


# =============================================================================
# Training & Locked Test Evaluation Loop
# =============================================================================
def train_and_eval_one(
    benchmark: str,
    variant: str,
    seed: int,
    tr_photos: list[dict],
    va_photos: list[dict],
    te_photos: list[dict],
    cfg: dict,
    *,
    stage1_probs_tr: dict[str, np.ndarray] | None = None,
    stage1_probs_va: dict[str, np.ndarray] | None = None,
    stage1_probs_te: dict[str, np.ndarray] | None = None,
    skip_if_done: bool = True,
) -> dict:
    run_dir = CACIE_OUT_ROOT / benchmark / f"{variant}__s{seed}"
    res_json = run_dir / "results_summary.json"
    if skip_if_done and res_json.is_file():
        print(f"[SKIP_DONE] {benchmark}/{variant}__s{seed}", flush=True)
        return json.loads(res_json.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_cacie_model(
        variant,
        source_root=CLIPSEG_SOURCE, sam2_checkpoint=SAM2_CHECKPOINT,
        img_size=cfg["crop_size"],
        whole_size=cfg["whole_size"],
        drop_path=0.25,
        clipseg_prompt=cfg["clipseg_prompt"],
    ).to(device)
    tot_m, trn_m = count_params_m(model)

    is_whole = bool(getattr(model, "is_whole", False))
    if is_whole:
        train_ds = CompactWholeDataset(
            tr_photos,
            samples_per_photo=cfg["whole_samples_per_photo"],
            whole_size=cfg["whole_size"],
            prior_dropout_p=0.20 if cfg["use_vlm"] else 0.0,
            seed=seed,
        )
        bs = 2 if cfg["whole_size"] >= 1024 else 4
        grad_accum = max(1, 4 // bs)
        base_lr = 2.0e-4
        epochs = int(cfg["whole_epochs"])
    else:
        train_ds = GenericLocalCrackDataset(
            tr_photos,
            crop_size=cfg["crop_size"],
            canon_max_long=cfg["canon_max_long"],
            samples_per_pos=cfg["samples_per_pos"],
            samples_per_neg=cfg["samples_per_neg"],
            global_probs=stage1_probs_tr if getattr(model, "use_global_cond", False) else None,
            prior_dropout_p=0.20 if (cfg["use_vlm"] and getattr(model, "use_prior", False)) else 0.0,
            global_dropout_p=0.30,
            seed=seed,
        )
        bs = cfg["batch_size"]
        grad_accum = cfg["grad_accum"]
        base_lr = 1.5e-4 if variant in ("upernet_swin_base", "clipseg_ft") else 2.5e-4
        epochs = int(cfg["epochs"])

    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=False)
    groups, grp_msg = build_llrd_param_groups(model, base_lr=base_lr, weight_decay=0.01, encoder_lr_mult=0.25, llrd=0.80)
    optimizer = torch.optim.AdamW(groups)
    criterion = FastDualScaleLoss(
        loss="wbce_iou_dice_sdm",
        pos_weight=cfg["pos_weight"],
        boundary_weight=cfg["sdm_weight"],
    )
    ema = ModelEMA(model, decay=0.992)

    warmup = 3
    best_val_score = -1.0
    best_ckpt = run_dir / "best.pt"
    t_start = time.perf_counter()

    print(
        f"\n[TRAIN] {benchmark} | {variant} | seed={seed} | params={tot_m:.2f}M (train={trn_m:.2f}M) "
        f"| epochs={epochs} | steps/ep={len(loader)} | {grp_msg}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        train_ds.set_epoch(ep)
        if ep <= warmup:
            lr_scale = ep / warmup
        else:
            prog = (ep - warmup) / max(1, epochs - warmup)
            lr_scale = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g, base_g in zip(optimizer.param_groups, groups):
            g["lr"] = base_g["lr"] * lr_scale

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for step, batch in enumerate(loader, 1):
            rgb = batch["rgb"].to(device, non_blocking=True)
            clahe = batch["clahe"].to(device, non_blocking=True)
            pri = batch["prior"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            phi = batch["phi"].to(device, non_blocking=True)
            pg = batch["p_global"].to(device, non_blocking=True) if "p_global" in batch else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(rgb, pri, clahe, pg, return_aux=True)
                logits, aux_list = out if isinstance(out, tuple) else (out, ())
            loss = criterion(logits.float(), mask, valid, phi)
            if aux_list:
                loss = loss + 0.25 * sum(criterion(a.float(), mask, valid, phi) for a in aux_list) / len(aux_list)

            (loss / grad_accum).backward()
            loss_sum += float(loss.detach().cpu())
            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

        if ep % 5 == 0 or ep >= epochs - 1:
            # Fast 1x validation during training; full D4 8x TTA runs on the best checkpoint below
            val_u8 = predict_split_compact(
                ema.ema, va_photos, device,
                canon_max_long=cfg["canon_max_long"], whole_size=cfg["whole_size"],
                crop_size=cfg["crop_size"], stride=cfg["stride"], tta_mode="none",
                global_probs=stage1_probs_va if getattr(model, "use_global_cond", False) else None,
            )
            val_s, _ = eval_compact_probs_native(val_u8, va_photos, threshold=0.50, compute_sweep=False, compute_cl=False)
            cur = val_s["macro_miou"]
            sel_metric = val_s["pos_macro_fg_iou"] if benchmark == "s2ds" else cur
            mark = ""
            if sel_metric > best_val_score:
                best_val_score = sel_metric
                torch.save({"model_state": ema.ema.state_dict(), "epoch": ep, "val_summary": val_s}, best_ckpt)
                mark = " *BEST*"
            print(
                f"  ep {ep:02d}/{epochs} | loss={loss_sum/max(1,len(loader)):.4f} "
                f"| val mIoU={cur*100:.2f}% | posFgIoU={val_s['pos_macro_fg_iou']:.4f}{mark}",
                flush=True,
            )

    train_sec = time.perf_counter() - t_start
    # Free training dataset RAM before full D4 8x TTA evaluation
    del train_ds, loader, optimizer, ema
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    va_u8 = predict_split_compact(
        model, va_photos, device,
        canon_max_long=cfg["canon_max_long"], whole_size=cfg["whole_size"],
        crop_size=cfg["crop_size"], stride=cfg["stride"], tta_mode="d4",
        global_probs=stage1_probs_va if getattr(model, "use_global_cond", False) else None,
    )
    te_u8 = predict_split_compact(
        model, te_photos, device,
        canon_max_long=cfg["canon_max_long"], whole_size=cfg["whole_size"],
        crop_size=cfg["crop_size"], stride=cfg["stride"], tta_mode="d4",
        global_probs=stage1_probs_te if getattr(model, "use_global_cond", False) else None,
    )

    val_raw_s, _ = eval_compact_probs_native(va_u8, va_photos, threshold=0.50, compute_sweep=True, compute_cl=True)
    test_raw_s, _ = eval_compact_probs_native(
        te_u8, te_photos, threshold=0.50, compute_sweep=True, compute_cl=True, use_gt_clutter=cfg["use_gt_clutter"]
    )

    # Calibrate threshold & optional w_g strictly on val
    best_thr, best_wg, best_cal = 0.50, 0.0, -1.0
    use_fusion = bool(getattr(model, "use_global_cond", False) and stage1_probs_va is not None and stage1_probs_te is not None)
    w_grid = [0.0, 0.25, 0.35, 0.45] if use_fusion else [0.0]
    thr_grid = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    for wg in w_grid:
        for thr in thr_grid:
            s_tmp, _ = eval_compact_probs_native(
                va_u8, va_photos, threshold=thr, wg=wg, stage1_probs=stage1_probs_va, compute_sweep=False, compute_cl=False
            )
            sc = s_tmp["pos_macro_fg_iou"] if benchmark == "s2ds" else s_tmp["macro_miou"]
            if sc > best_cal:
                best_cal, best_wg, best_thr = sc, wg, thr

    val_cal_s, val_cal_rows = eval_compact_probs_native(
        va_u8, va_photos, threshold=best_thr, wg=best_wg, stage1_probs=stage1_probs_va, compute_sweep=True, compute_cl=True
    )
    test_cal_s, test_cal_rows = eval_compact_probs_native(
        te_u8, te_photos, threshold=best_thr, wg=best_wg, stage1_probs=stage1_probs_te,
        compute_sweep=True, compute_cl=True, use_gt_clutter=cfg["use_gt_clutter"],
    )

    # Save Stage II-A whole-image probability caches (train/val/test) for downstream Stage II-B cascade
    if is_whole:
        tr_u8 = predict_split_compact(
            model, tr_photos, device,
            canon_max_long=cfg["canon_max_long"], whole_size=cfg["whole_size"],
            crop_size=cfg["crop_size"], stride=cfg["stride"], tta_mode="d4",
        )
        for sp_name, pdict in (("train", tr_u8), ("val", va_u8), ("test", te_u8)):
            pdir = run_dir / "stage1_probs" / sp_name
            pdir.mkdir(parents=True, exist_ok=True)
            for sid, u8_arr in pdict.items():
                h, w = u8_arr.shape
                cw, ch = canonical_resize_size(w, h, 1024)
                ps = u8_arr if (cw, ch) == (w, h) else cv2.resize(u8_arr, (cw, ch), interpolation=cv2.INTER_AREA)
                Image.fromarray(ps, mode="L").save(pdir / f"{sid}.png")

    result = {
        "benchmark": benchmark,
        "variant": variant,
        "seed": seed,
        "params_total_m": round(tot_m, 3),
        "params_trainable_m": round(trn_m, 3),
        "best_epoch": int(ckpt["epoch"]),
        "train_seconds": round(train_sec, 1),
        "calibrated_wg": best_wg,
        "calibrated_thr": best_thr,
        "val_raw": val_raw_s,
        "test_raw": test_raw_s,
        "val_cal": val_cal_s,
        "test_cal": test_cal_s,
        "gates": model.gate_summary(),
    }
    res_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "per_photo_test_cal.json").write_text(json.dumps(test_cal_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "per_photo_val_cal.json").write_text(json.dumps(val_cal_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[DONE] {benchmark}/{variant}__s{seed} | val mIoU={val_cal_s['macro_miou']*100:.2f}% "
        f"| test mIoU={test_cal_s['macro_miou']*100:.2f}% | posFgIoU={test_cal_s['pos_macro_fg_iou']:.4f} "
        f"| ODS={test_cal_s['ods_f1']*100:.2f}% | OIS={test_cal_s['ois_f1']*100:.2f}% "
        f"| CL1.0={test_cal_s['macro_cl_1_0']*100:.2f}% | train={train_sec:.0f}s",
        flush=True,
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def load_stage1_probs(stage1_dir: Path, split: str) -> dict[str, np.ndarray]:
    pdir = stage1_dir / "stage1_probs" / split
    out = {}
    for p in sorted(pdir.glob("*.png")):
        out[p.stem] = np.array(Image.open(p), copy=True).astype(np.float32) / 255.0
    return out


def run_efficiency_profile() -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from domain_prior_builder import DomainMacroPriorEngine
    from skeleton_polylines_v2 import skeleton_polylines
    from skimage.morphology import skeletonize

    tr_photos = _load_manifest_records(TUNNEL_PREPARED / "manifest_train.csv")
    sorted_p = sorted(tr_photos, key=lambda x: x["orig_w"] * x["orig_h"])
    reps = [
        ("1MP_Kuren", sorted_p[0]),
        ("2MP_Tongtong", sorted_p[len(sorted_p) * 3 // 4]),
        ("48MP_Tongtong", sorted_p[-1]),
    ]
    report = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", "models": {}, "end_to_end": []}

    x = torch.rand(1, 3, 512, 512, device=device)
    pr = torch.rand(1, 5, 512, 512, device=device)
    cl = torch.rand(1, 1, 512, 512, device=device)
    pg = torch.rand(1, 1, 512, 512, device=device)
    for v in ("deeplabv3plus_r50", "unetplusplus_r50", "segformer_mit_b1", "manet_r50", "upernet_swin_base", "clipseg_ft", "swin_base_whole_vlm", "hetero_cascade_vlm"):
        m = build_cacie_model(v, img_size=512, whole_size=1024 if v == "swin_base_whole_vlm" else 512).to(device).eval()
        tot_m, _ = count_params_m(m)
        inp_x = torch.rand(1, 3, 1024, 1024, device=device) if v == "swin_base_whole_vlm" else x
        inp_p = torch.rand(1, 5, 1024, 1024, device=device) if v == "swin_base_whole_vlm" else pr
        inp_c = torch.rand(1, 1, 1024, 1024, device=device) if v == "swin_base_whole_vlm" else cl
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for _ in range(3):
                _ = m(inp_x, inp_p, inp_c, pg)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(15):
                _ = m(inp_x, inp_p, inp_c, pg)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 15.0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        report["models"][v] = {"input_hw": "1024x1024" if v == "swin_base_whole_vlm" else "512x512", "params_m": round(tot_m, 2), "latency_ms": round(ms, 2), "peak_vram_gb": round(peak_gb, 2)}
        del m
        torch.cuda.empty_cache()

    p1 = DomainMacroPriorEngine("tunnel_face", device=str(device), use_sam2=True)
    m_s1 = build_cacie_model("swin_base_whole_vlm", whole_size=1024).to(device).eval()
    m_s2 = build_cacie_model("hetero_cascade_vlm", img_size=512).to(device).eval()

    for label, ph in reps:
        rgb = read_photo_rgb(ph)
        mask = read_photo_mask(ph)
        t0 = time.perf_counter()
        _, _ = p1.predict(Image.fromarray(rgb))
        t_stage1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_glob_1x = predict_single_photo(m_s1, ph, device, whole_size=1024, tta_mode="none")
        t_s2a_1x = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = predict_single_photo(m_s1, ph, device, whole_size=1024, tta_mode="d4")
        t_s2a_d4 = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = predict_single_photo(m_s2, ph, device, canon_max_long=1536, crop_size=512, stride=256, tta_mode="none", global_prob=p_glob_1x)
        t_s2b_1x = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = predict_single_photo(m_s2, ph, device, canon_max_long=1536, crop_size=512, stride=256, tta_mode="d4", global_prob=p_glob_1x)
        t_s2b_d4 = time.perf_counter() - t0
        t0 = time.perf_counter()
        sk = skeletonize(mask > 0)
        _ = skeleton_polylines(sk)
        t_stage3 = time.perf_counter() - t0
        report["end_to_end"].append({
            "case": label, "source_id": ph["source_id"], "resolution": f"{ph['orig_w']}x{ph['orig_h']}",
            "megapixels": round(ph["orig_w"] * ph["orig_h"] / 1e6, 2),
            "stage1_vlm_sam2_s": round(t_stage1, 3),
            "stage2a_swin_1x_s": round(t_s2a_1x, 3), "stage2a_swin_d4_s": round(t_s2a_d4, 3),
            "stage2b_cnxv2_1x_s": round(t_s2b_1x, 3), "stage2b_cnxv2_d4_s": round(t_s2b_d4, 3),
            "stage3_vectorize_s": round(t_stage3, 3),
            "total_fast_1x_s": round(t_stage1 + t_s2a_1x + t_s2b_1x + t_stage3, 3),
            "total_full_d4_s": round(t_stage1 + t_s2a_d4 + t_s2b_d4 + t_stage3, 3),
        })

    out_path = CACIE_OUT_ROOT / "efficiency_profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def run_benchmark_suite(benchmark: str, variants: list[str], seed: int = 42, skip_if_done: bool = True) -> None:
    tr, va, te, cfg = load_benchmark_data(benchmark)
    print(f"\n================ BENCHMARK: {benchmark} (train={len(tr)}, val={len(va)}, test={len(te)}) ================", flush=True)
    s1_variant = "swin_base_whole_vlm" if cfg["use_vlm"] else "swin_base_whole_rgb"
    results = []
    for v in variants:
        s1_tr = s1_va = s1_te = None
        if v in ("hetero_cascade_vlm", "hetero_cascade_noprior"):
            s1_dir = CACIE_OUT_ROOT / benchmark / f"{s1_variant}__s{seed}"
            if not (s1_dir / "stage1_probs/test").is_dir():
                train_and_eval_one(benchmark, s1_variant, seed, tr, va, te, cfg, skip_if_done=skip_if_done)
            s1_tr = load_stage1_probs(s1_dir, "train")
            s1_va = load_stage1_probs(s1_dir, "val")
            s1_te = load_stage1_probs(s1_dir, "test")

        res = train_and_eval_one(
            benchmark, v, seed, tr, va, te, cfg,
            stage1_probs_tr=s1_tr, stage1_probs_va=s1_va, stage1_probs_te=s1_te,
            skip_if_done=skip_if_done,
        )
        results.append(res)

    lb_path = CACIE_OUT_ROOT / benchmark / f"leaderboard_s{seed}.csv"
    with lb_path.open("w", encoding="utf-8-sig", newline="") as f:
        cols = [
            "variant", "params_m", "val_macro_miou", "test_macro_miou", "test_micro_miou",
            "test_fg_iou", "test_pos_fg_iou", "test_ods_f1", "test_ois_f1", "test_aiu", "test_cl_1_0", "test_nr_fp",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            tc, vc = r["test_cal"], r["val_cal"]
            w.writerow({
                "variant": r["variant"], "params_m": r["params_total_m"],
                "val_macro_miou": round(vc["macro_miou"] * 100, 2),
                "test_macro_miou": round(tc["macro_miou"] * 100, 2),
                "test_micro_miou": round(tc["micro_miou"] * 100, 2),
                "test_fg_iou": round(tc["macro_fg_iou"], 4),
                "test_pos_fg_iou": round(tc["pos_macro_fg_iou"], 4),
                "test_ods_f1": round(tc["ods_f1"] * 100, 2),
                "test_ois_f1": round(tc["ois_f1"] * 100, 2),
                "test_aiu": round(tc["aiu"] * 100, 2),
                "test_cl_1_0": round(tc["macro_cl_1_0"] * 100, 2),
                "test_nr_fp": round(tc["nonrock_fp_permille"], 4) if tc["nonrock_fp_permille"] is not None else "",
            })
    print(f"\nSaved leaderboard: {lb_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=("tunnel_face", "deepcrack", "s2ds", "geocrack", "efficiency"))
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", type=Path, default=None, help="Root folder containing GeoCrack/S2DS/DeepCrack.")
    ap.add_argument("--output-root", type=Path, default=None, help="Output directory for manifests, checkpoints, metrics.")
    ap.add_argument("--manifest-dir", type=Path, default=None, help="Custom manifest directory (for tunnel_face).")
    ap.add_argument("--clipseg-source", type=str, default=None, help="HF repo ID or local CLIPSeg dir.")
    ap.add_argument("--sam2-checkpoint", type=Path, default=None, help="Path to sam2_hiera_large.pt or SAM 2 dir.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    global OPEN_BENCH_ROOT, CACIE_OUT_ROOT, TUNNEL_PREPARED, CLIPSEG_SOURCE, SAM2_CHECKPOINT
    if args.data_root is not None:
        OPEN_BENCH_ROOT = args.data_root.resolve()
    if args.output_root is not None:
        CACIE_OUT_ROOT = args.output_root.resolve()
    if args.manifest_dir is not None:
        TUNNEL_PREPARED = args.manifest_dir.resolve()
    CLIPSEG_SOURCE = args.clipseg_source
    SAM2_CHECKPOINT = args.sam2_checkpoint

    if args.benchmark == "efficiency":
        run_efficiency_profile()
        return

    if args.variants:
        variants = args.variants
    elif args.benchmark == "tunnel_face":
        variants = [
            "deeplabv3plus_r50", "unetplusplus_r50", "segformer_mit_b1",
            "manet_r50", "crackformer", "upernet_swin_base", "clipseg_ft", "sam2_ft", "vlm_hardcrop_cnxv2",
        ]
    elif args.benchmark == "deepcrack":
        variants = [
            "deeplabv3plus_r50", "unetplusplus_r50", "segformer_mit_b1",
            "manet_r50", "crackformer", "upernet_swin_base", "clipseg_ft", "sam2_ft",
            "cnxv2_local_rgb", "swin_base_whole_rgb", "hetero_cascade_noprior",
        ]
    else:  # geocrack or s2ds
        variants = [
            "deeplabv3plus_r50", "unetplusplus_r50", "segformer_mit_b1",
            "manet_r50", "crackformer", "upernet_swin_base", "clipseg_ft", "sam2_ft", "vlm_hardcrop_cnxv2",
            "cnxv2_local_rgb", "swin_base_whole_vlm", "hetero_cascade_vlm",
        ]
    run_benchmark_suite(args.benchmark, variants, seed=args.seed, skip_if_done=(not args.force))


if __name__ == "__main__":
    main()
