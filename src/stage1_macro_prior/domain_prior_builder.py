"""Generalized Frozen VLM (CLIPSeg) + SAM 2 Macro-Scene Spatial Prior Engine for Multi-Domain Benchmarks.

Reuses the exact frozen CLIPSeg + SAM 2 Hiera-L soft-fusion formula from `p1_engine.py` while
supporting zero-shot 4-class macro prompt specification across geological and civil domains:
  - tunnel_face : rock_face vs (arch_lining, floor_rubble, machinery)
  - geocrack    : exposed_rock vs (vegetation, soil_debris, sky_bg)
  - s2ds        : concrete_surface vs (vegetation, spall_rust, non_struct_bg)
"""
from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter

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
import torch

from p1_engine import _load_clip, _load_sam, _restore, _score, _soften, inner_box  # noqa: E402
from p1_geometry import cache_size  # noqa: E402


DOMAIN_PROMPTS: dict[str, dict[str, str]] = {
    "tunnel_face": {
        "rock_face": "rough blasted rock wall",
        "arch_lining": "smooth concrete arch ceiling",
        "floor_rubble": "loose crushed stones and gravel pile",
        "machinery": "metal construction machine",
    },
    "geocrack": {
        "rock_face": "rough exposed geological rock outcrop",
        "vegetation": "green grass bushes moss and plants",
        "soil_debris": "loose soil dirt sand and gravel",
        "sky_bg": "open blue sky clouds and distant background",
    },
    "s2ds": {
        "concrete_surface": "concrete wall bridge structural surface",
        "vegetation": "green plants moss weeds and leaves",
        "spall_rust": "rusted metal corrosion and spalled debris",
        "non_struct_bg": "sky trees equipment and non concrete background",
    },
}


def _generic_deterministic_prompts(
    margin: np.ndarray,
    probs4: np.ndarray,
    size_wh: tuple[int, int],
    *,
    border_frac: float = 0.10,
) -> dict:
    """Domain-agnostic deterministic positive (EDT centroid + FPS) and negative prompt generator for SAM 2."""
    w, h = size_wh
    m = margin
    y0 = int(round(border_frac * h))
    y1 = max(int(round((1.0 - border_frac) * h)), y0 + 1)
    x0 = int(round(border_frac * w))
    x1 = max(int(round((1.0 - border_frac) * w)), x0 + 1)
    inner = np.zeros((h, w), dtype=bool)
    inner[y0:y1, x0:x1] = True

    vals = m[inner]
    thr = max(0.50, float(np.quantile(vals, 0.65)))
    cand = (m >= thr) & inner
    if cand.mean() < 0.05 or int(cand.sum()) < 4:
        for q in (0.75, 0.80, 0.85):
            cand = (m >= float(np.quantile(vals, q))) & inner
            if int(cand.sum()) >= 4:
                break

    num_lbl, lbl = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    if num_lbl > 1:
        counts = np.bincount(lbl.ravel())[1:]
        cmax = lbl == (int(np.argmax(counts)) + 1)
    else:
        cmax = cand

    ys_c, xs_c = np.nonzero(cmax)
    if xs_c.size == 0:
        cx, cy = w // 2, h // 2
        box = [x0, y0, x1, y1]
        pos_pts = [[cx, cy]]
    else:
        box = [int(xs_c.min()), int(ys_c.min()), int(xs_c.max()), int(ys_c.max())]
        edt = cv2.distanceTransform(cmax.astype(np.uint8), cv2.DIST_L2, 5)
        edt_max = float(edt.max())
        best_idx = int(np.argmax(edt))
        py0, px0 = divmod(best_idx, w)
        pos_pts = [[int(px0), int(py0)]]

        core = cmax & (edt >= 0.25 * edt_max)
        cy_arr, cx_arr = np.nonzero(core)
        if cx_arr.size < 3:
            cy_arr, cx_arr = ys_c, xs_c
        step = max(1, cx_arr.size // 4000)
        cand_xy = np.stack([cx_arr[::step], cy_arr[::step]], axis=1).astype(np.float32)
        for _ in range(3):
            if cand_xy.shape[0] == 0:
                break
            chosen = np.asarray(pos_pts, dtype=np.float32)
            d2 = ((cand_xy[:, None, :] - chosen[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
            nxt = cand_xy[int(np.argmax(d2))]
            pos_pts.append([int(nxt[0]), int(nxt[1])])

    min_sep2 = (0.04 * min(w, h)) ** 2
    neg_pts: list[list[int]] = []
    all_pts = list(pos_pts)
    for cls_idx in (1, 2, 3):
        p_cls = probs4[cls_idx]
        if float(np.quantile(p_cls, 0.99)) < 0.35:
            continue
        q85 = float(np.quantile(p_cls, 0.85))
        neg_mask = (p_cls >= max(0.35, q85)) & (~cmax)
        ny, nx = np.nonzero(neg_mask)
        if nx.size == 0:
            continue
        step = max(1, nx.size // 4000)
        ny, nx = ny[::step], nx[::step]
        scores = p_cls[ny, nx]
        order = np.argsort(-scores)
        picked = 0
        for oi in order:
            px, py = int(nx[oi]), int(ny[oi])
            if all((px - qx) ** 2 + (py - qy) ** 2 >= min_sep2 for qx, qy in all_pts):
                neg_pts.append([px, py])
                all_pts.append([px, py])
                picked += 1
                if picked >= 2:
                    break

    point_coords = pos_pts + neg_pts
    point_labels = [1] * len(pos_pts) + [0] * len(neg_pts)
    return {
        "point_coords": point_coords,
        "point_labels": point_labels,
        "box": box,
        "n_pos": len(pos_pts),
        "n_neg": len(neg_pts),
    }


class DomainMacroPriorEngine:
    """Zero-shot domain-promptable frozen CLIPSeg + SAM 2 5-channel spatial prior engine."""

    def __init__(
        self,
        domain: str = "tunnel_face",
        *,
        clipseg_source: str | Path | None = None,
        sam2_checkpoint: str | Path | None = None,
        custom_prompts: dict[str, str] | None = None,
        device: str = "cuda",
        use_sam2: bool = True,
    ):
        if custom_prompts is not None:
            if len(custom_prompts) != 4:
                raise ValueError("custom_prompts must define exactly 4 mutually exclusive classes")
            self.domain = domain
            self.prompts = dict(custom_prompts)
        else:
            if domain not in DOMAIN_PROMPTS:
                raise ValueError(f"Unknown domain {domain!r}; expected one of {list(DOMAIN_PROMPTS)}")
            self.domain = domain
            self.prompts = DOMAIN_PROMPTS[domain]

        self.channels = [f"{k}_t1" for k in self.prompts] + ["sam2_target_prior"]
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        _, self.clip, _ = _load_clip(clipseg_source, self.device)
        self.group_key = f"domain_{self.domain}"
        self.sam = None
        if use_sam2:
            self.sam, _ = _load_sam(sam2_checkpoint, self.device)

    @torch.inference_mode()
    def predict(self, rgb: Image.Image) -> tuple[np.ndarray, dict]:
        t0 = perf_counter()
        rgb = rgb.convert("RGB")
        raw_logits = self.clip.predict_logits(rgb, list(self.prompts.values()), cache_key=self.group_key)
        x0, y0, x1, y1 = inner_box(*rgb.size)
        logits = raw_logits[:, y0:y1, x0:x1]
        margin = torch.sigmoid(logits[0] - torch.amax(logits[1:], dim=0))
        native = torch.cat((torch.softmax(logits, dim=0), margin[None]), dim=0)

        cw, ch = cache_size(*rgb.size)
        cache = _restore(native, (cw, ch))
        prob, margin_c = cache[:4], cache[4]

        w_sam = 0.0
        area_ratio = None
        branch_iou = None
        best_score = None
        blended = margin_c

        if self.sam is not None:
            prompt = _generic_deterministic_prompts(margin_c, prob, (cw, ch))
            xy = np.asarray(prompt["point_coords"], dtype=np.float32)
            box = np.asarray(prompt["box"], dtype=np.float32)
            labels = np.asarray(prompt["point_labels"], dtype=np.int32)
            rock = prob[0]
            mass = float(np.sum(rock, dtype=np.float64))
            if 0 < mass < rock.size:
                rgb_sam = rgb if rgb.size == (cw, ch) else rgb.resize((cw, ch), Image.Resampling.BILINEAR)
                branch_best, branch_masks = {}, {}
                try:
                    self.sam.set_image(np.asarray(rgb_sam))
                    self.sam._orig_hw = [(ch, cw)]
                    for variant in ("points", "points_box"):
                        sam_logits, quality, _ = self.sam.predict(
                            point_coords=xy,
                            point_labels=labels,
                            box=box if variant == "points_box" else None,
                            return_logits=True,
                            multimask_output=True,
                            normalize_coords=True,
                        )
                        for i in range(3):
                            row, mask = _score(sam_logits[i], quality[i], variant, i, rock, mass)
                            if row["valid"] and (variant not in branch_best or row["score"] > branch_best[variant]["score"]):
                                branch_best[variant], branch_masks[variant] = row, mask
                finally:
                    self.sam.reset_predictor()
                if branch_best:
                    winner = max(branch_best.values(), key=lambda item: item["score"])
                    if len(branch_masks) == 2:
                        a, b = branch_masks.values()
                        branch_iou = float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))
                    area_ratio = float(winner["area_fraction"])
                    best_score = float(winner["score"])
                    w_area = 1.0 if 0.18 <= area_ratio <= 0.85 else 0.25
                    w_agree = float(np.clip((branch_iou - 0.30) / 0.40, 0.0, 1.0)) if branch_iou is not None else 0.0
                    w_conf = float(np.clip((best_score - 0.45) / 0.30, 0.0, 1.0))
                    w_sam = float(w_area * 0.5 * (w_agree + w_conf))
                    soft = _soften(branch_masks[winner["variant"]])
                    blended = w_sam * soft + (1.0 - w_sam) * margin_c

        out = np.concatenate([prob, blended[None]], axis=0).astype(np.float16)
        meta = {
            "domain": self.domain,
            "channel_names": self.channels,
            "source_width": rgb.width,
            "source_height": rgb.height,
            "cache_width": cw,
            "cache_height": ch,
            "w_sam": round(w_sam, 4),
            "area_ratio": round(area_ratio, 4) if area_ratio is not None else None,
            "branch_iou": round(branch_iou, 4) if branch_iou is not None else None,
            "best_score": round(best_score, 4) if best_score is not None else None,
            "elapsed_seconds": round(perf_counter() - t0, 4),
        }
        return out, meta
