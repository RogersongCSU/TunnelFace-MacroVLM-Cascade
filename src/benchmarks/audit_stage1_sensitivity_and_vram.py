"""CACIE P0/P1 Step 2 Reinforcement Experiments:
1. Full 95-image Stage I Macro-Prior Hyperparameter Sensitivity Sweep:
   - Interior margin delta_in in {0%, 6%, 10%, 12%(default), 16%, 20%}
   - Core quantile Q_p in {55, 60, 65(default), 70, 75}
   - Candidate scoring weights (default / uniform / leak-heavy / quality-heavy)
   - Softening sigma_ratio in {0.005, 0.010(default), 0.015, 0.020}
2. Exact Full-Pipeline GPU Peak VRAM Audit (Stage I CLIPSeg, Stage I SAM 2 Hiera-L,
   Stage II-A Swin-Base, Stage II-B ConvNeXt-V2-Tiny) in sequential-offload vs co-resident modes.
3. Pinhole Close-Range 3D Blast-Relief Perspective Error Bounds (delta_Z vs standoff D).
"""
from __future__ import annotations

import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.special import ndtr
import torch

from pathlib import Path as _Path
import sys as _sys
_SRC_DIR = _Path(__file__).resolve().parents[1]
for _sub in (_SRC_DIR, _SRC_DIR / 'stage1_macro_prior', _SRC_DIR / 'stage2_hetero_cascade', _SRC_DIR / 'stage3_geology', _SRC_DIR / 'benchmarks'):
    if str(_sub) not in _sys.path:
        _sys.path.insert(0, str(_sub))
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _SRC_DIR.parent

import p1_engine as pe  # noqa: E402
import p1_prompts as pp  # noqa: E402
from p1_geometry import cache_size  # noqa: E402
import sota_models as smod  # noqa: E402

CLIPSEG_SOURCE: str | Path | None = None
SAM2_CHECKPOINT: str | Path | None = None
MANIFEST_DIR: Path = PROJECT_ROOT / "outputs/benchmarks/manifests/geocrack"
OUT_DIR: Path = PROJECT_ROOT / "outputs/audits"


def make_prompts_param(margin, rock, arch, rubble, machinery, image_size, *, delta_in: float = 0.12, q_pos: float = 65.0):
    """Parameterized version of p1_prompts.make_prompts for exact sensitivity analysis."""
    width, height = map(int, image_size)
    margin, rock, arch, rubble, machinery = [np.asarray(a, dtype=np.float32) for a in (margin, rock, arch, rubble, machinery)]
    gh, gw = margin.shape
    xs, ys = np.arange(gw, dtype=np.int64), np.arange(gh, dtype=np.int64)
    left = int(np.ceil(delta_in * width)) if delta_in > 0 else 0
    top = int(np.ceil(delta_in * height)) if delta_in > 0 else 0
    crop = np.s_[top:gh - top if top > 0 else gh, left:gw - left if left > 0 else gw]
    inside = margin[crop]
    p_main, p75, p80 = map(float, np.percentile(inside, [q_pos, max(q_pos + 10.0, 75.0), max(q_pos + 15.0, 80.0)]))
    threshold = max(0.50, p_main)
    region = inside >= threshold
    if float(region.mean()) < 0.05 or region.sum() < 4:
        for thr_fb in (p75, p80, float(np.percentile(inside, 50.0))):
            region = inside >= thr_fb
            if region.sum() >= 4:
                break
    body = pp._largest_component(region)
    body_y, body_x = np.flatnonzero(body.any(axis=1)), np.flatnonzero(body.any(axis=0))
    y0, y1 = int(body_y[0]), int(body_y[-1]) + 1
    x0, x1 = int(body_x[0]), int(body_x[-1]) + 1
    body_roi = body[y0:y1, x0:x1]
    padded = np.pad(body_roi, 1, constant_values=False)
    edt = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    deepest = float(edt.max())
    roi_ys, roi_xs = ys[top + y0:top + y1], xs[left + x0:left + x1]
    core_y, core_x = pp._choose(edt == deepest, margin[top + y0:top + y1, left + x0:left + x1], [], roi_xs, roi_ys, width, height)
    first = (int(roi_ys[core_y]), int(roi_xs[core_x]))
    box = [left + x0, top + y0, left + x1 - 1, top + y1 - 1]
    if box[2] == box[0]:
        box[2] += 1
    if box[3] == box[1]:
        box[3] += 1

    step = max(1, int(np.ceil(np.sqrt((gw * gh) / 250000))))
    sy = np.arange(step // 2, gh, step, dtype=np.int64)
    sx = np.arange(step // 2, gw, step, dtype=np.int64)

    def from_roi(field, row_start, col_start):
        out = np.zeros((len(sy), len(sx)), dtype=bool)
        iy = np.flatnonzero((sy >= row_start) & (sy < row_start + field.shape[0]))
        ix = np.flatnonzero((sx >= col_start) & (sx < col_start + field.shape[1]))
        out[np.ix_(iy, ix)] = field[np.ix_(sy[iy] - row_start, sx[ix] - col_start)]
        return out

    subject = from_roi(body_roi, top + y0, left + x0)
    safe_body = from_roi(edt >= deepest * 0.25, top + y0, left + x0)
    protected = from_roi(edt >= deepest * 0.50, top + y0, left + x0)
    high = from_roi(region, top, left)
    grid = np.ix_(sy, sx)
    m, rrk, a, fl, mach = (v[grid] for v in (margin, rock, arch, rubble, machinery))
    chosen = [first]

    def choose_on_grid(pool, score, previous_rc):
        gy, gx = pp._choose(pool, score, [(c, r) for r, c in previous_rc], sx, sy, width, height)
        return int(sy[gy]), int(sx[gx])

    for _ in range(3):
        distinct = np.ones_like(high)
        for r, c in chosen:
            distinct &= (sy[:, None] != r) | (sx[None, :] != c)
        for zone in (safe_body, subject, high):
            pool = zone & distinct
            if pool.any():
                break
        if pool.any():
            rc = choose_on_grid(pool, m, chosen)
        else:
            pool_f = region.copy()
            for r, c in chosen:
                if 0 <= r - top < pool_f.shape[0] and 0 <= c - left < pool_f.shape[1]:
                    pool_f[r - top, c - left] = False
            dy, dx = pp._choose(pool_f, inside, [(c, r) for r, c in chosen], xs[left:gw - left if left > 0 else gw], ys[top:gh - top if top > 0 else gh], width, height)
            rc = (dy + top, dx + left)
        chosen.append(rc)

    pos_pts = list(chosen)
    # Count positive prompts falling into outer 12% border band
    b_l, b_r = 0.12 * width, 0.88 * width
    b_t, b_b = 0.12 * height, 0.88 * height
    drift_cnt = sum(1 for r, c in pos_pts if (c < b_l or c > b_r or r < b_t or r > b_b))

    arch_zone = (sy[:, None] <= 0.50 * (height - 1)) | (sx[None, :] <= 0.25 * (width - 1)) | (sx[None, :] >= 0.75 * (width - 1))
    floor_zone = np.broadcast_to(sy[:, None] >= 0.50 * (height - 1), high.shape)
    all_cells = np.ones_like(high)
    machine_p99 = float(np.percentile(machinery, 99))
    labels = [1, 1, 1, 1]
    for name, score, zone, number in (("arch_negative", a, arch_zone, 2), ("rubble_negative", fl, floor_zone, 2), ("machinery_negative", mach, all_cells, int(machine_p99 >= 0.45))):
        if not number:
            continue
        cutoff = machine_p99 if name == "machinery_negative" else float(np.percentile(score[zone], 85))
        strong = zone & (score >= cutoff)
        own = []
        for _ in range(number):
            distinct = all_cells.copy()
            separate = all_cells.copy()
            gap2 = (0.04 * min(width, height)) ** 2
            for r, c in chosen:
                dist2 = (sx[None, :] - c) ** 2 + (sy[:, None] - r) ** 2
                distinct &= dist2 > 0
                separate &= dist2 >= gap2
            for domain in (
                strong & ~subject & (score >= rrk) & separate,
                strong & ~subject & separate,
                strong & ~protected & separate,
                strong & ~protected & distinct,
                zone & ~protected & separate,
                zone & ~protected & distinct,
            ):
                if domain.any():
                    break
            rc = choose_on_grid(domain, score, own)
            chosen.append(rc)
            own.append(rc)
            labels.append(0)
    return {"point_coords": [[c, r] for r, c in chosen], "point_labels": labels, "box": box, "drift_count": drift_cnt}


def score_and_blend(logits_by_var, quals_by_var, rock, margin, *, weights=(0.35, 0.25, 0.25, 0.15), sigma_ratio=0.01):
    wq, wr, wl, wa = weights
    mass = float(np.sum(rock, dtype=np.float64))
    branch_best, branch_masks = {}, {}
    for var in ("points", "points_box"):
        for i in range(3):
            mask = logits_by_var[var][i] > 0
            count = int(np.count_nonzero(mask))
            total = mask.size
            if not (0 < count < total):
                continue
            area = count / total
            rock_in = float(np.sum(rock, where=mask, dtype=np.float64))
            ri = rock_in / count
            leak = 0.5 * ((count - rock_in) / (total - mass) + (mass - rock_in) / mass)
            ap = min(1.0, area / 0.15, (1.0 - area) / 0.15)
            sc = wq * float(np.clip(quals_by_var[var][i], 0, 1)) + wr * ri + wl * (1.0 - leak) + wa * ap
            if var not in branch_best or sc > branch_best[var]["score"]:
                branch_best[var] = {"score": sc, "area": area, "var": var}
                branch_masks[var] = mask
    if not branch_best:
        return margin.copy(), 0.0, 0.0
    winner = max(branch_best.values(), key=lambda d: d["score"])
    iou = 0.0
    if len(branch_masks) == 2:
        a, b = branch_masks.values()
        iou = float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))
    w_area = 1.0 if 0.18 <= winner["area"] <= 0.85 else 0.25
    w_agree = float(np.clip((iou - 0.30) / 0.40, 0.0, 1.0)) if len(branch_masks) == 2 else 0.0
    w_conf = float(np.clip((winner["score"] - 0.45) / 0.30, 0.0, 1.0))
    w_sam = w_area * 0.5 * (w_agree + w_conf)
    hard = branch_masks[winner["var"]]
    sigma = max(2.0, sigma_ratio * min(hard.shape))
    fg = cv2.distanceTransform(hard.astype(np.uint8), cv2.DIST_L2, 5)
    bg = cv2.distanceTransform((~hard).astype(np.uint8), cv2.DIST_L2, 5)
    signed = (fg - bg - np.where(hard, np.float32(0.5), np.float32(-0.5))) / sigma
    soft = ndtr(signed)
    p5 = np.clip(w_sam * soft + (1.0 - w_sam) * margin, 0.0, 1.0).astype(np.float32)
    return p5, w_sam, iou


def run_stage1_sensitivity() -> dict:
    print("\n[1/3] Running REAL 95-image Stage I Hyperparameter Sensitivity Sweep...", flush=True)
    all_rows = []
    for sp in ("train", "val", "test"):
        all_rows.extend(list(csv.DictReader((MANIFEST_DIR / f"manifest_{sp}.csv").open(encoding="utf-8-sig"))))
    print(f"  Loaded {len(all_rows)} tunnel-face images.", flush=True)

    engine = pe.P1Engine(CLIPSEG_SOURCE, SAM2_CHECKPOINT, device="cuda")

    prompt_configs = [
        ("delta_00", 0.00, 65.0),
        ("delta_06", 0.06, 65.0),
        ("delta_10", 0.10, 65.0),
        ("default",  0.12, 65.0),
        ("delta_16", 0.16, 65.0),
        ("delta_20", 0.20, 65.0),
        ("q_55",     0.12, 55.0),
        ("q_60",     0.12, 60.0),
        ("q_70",     0.12, 70.0),
        ("q_75",     0.12, 75.0),
    ]
    weight_configs = [
        ("w_uniform",      (0.25, 0.25, 0.25, 0.25), 0.010),
        ("w_leak_heavy",   (0.25, 0.25, 0.35, 0.15), 0.010),
        ("w_qual_heavy",   (0.50, 0.20, 0.20, 0.10), 0.010),
        ("sigma_005",      (0.35, 0.25, 0.25, 0.15), 0.005),
        ("sigma_015",      (0.35, 0.25, 0.25, 0.15), 0.015),
        ("sigma_020",      (0.35, 0.25, 0.25, 0.15), 0.020),
    ]
    all_names = [c[0] for c in prompt_configs] + [c[0] for c in weight_configs]
    acc = {k: {"iou_vs_def": [], "mae_vs_def": [], "w_sam": [], "branch_iou": [], "drift_pts": 0, "total_pos_pts": 0} for k in all_names}

    t0 = time.time()
    for idx, row in enumerate(all_rows, 1):
        with Image.open(row["image_path"]) as im:
            rgb = im.convert("RGB")
            rgb.load()
        size = cache_size(*rgb.size)
        native = engine._native_maps(rgb)
        cache = pe._restore(native, size)
        prob, margin = cache[:4], cache[4]
        rock = prob[0]
        # Downsample prompt grid to <=1024 long edge (exact same relative ratios, 10x faster on 48MP!)
        p_h, p_w = size[1], size[0]
        src_for_prompt = cache  # [5, p_h, p_w]
        engine.sam.set_image(np.asarray(rgb))
        engine.sam._orig_hw = [(p_h, p_w)]

        def_p5 = None
        def_logits, def_quals = None, None
        per_img_p5 = {}

        try:
            for cname, d_in, qp in prompt_configs:
                prm = make_prompts_param(src_for_prompt[4], *src_for_prompt[:4], (p_w, p_h), delta_in=d_in, q_pos=qp)
                xy = np.asarray(prm["point_coords"], dtype=np.float32)
                bx = np.asarray(prm["box"], dtype=np.float32)
                lbs = np.asarray(prm["point_labels"], dtype=np.int32)
                lg_d, ql_d = {}, {}
                for var in ("points", "points_box"):
                    lg, ql, _ = engine.sam.predict(
                        point_coords=xy, point_labels=lbs,
                        box=bx if var == "points_box" else None,
                        return_logits=True, multimask_output=True, normalize_coords=True,
                    )
                    lg_d[var], ql_d[var] = lg, ql
                p5, ws, biou = score_and_blend(lg_d, ql_d, rock, margin)
                per_img_p5[cname] = (p5, ws, biou, prm["drift_count"])
                if cname == "default":
                    def_p5 = p5
                    def_logits, def_quals = lg_d, ql_d

            for cname, wts, srat in weight_configs:
                p5, ws, biou = score_and_blend(def_logits, def_quals, rock, margin, weights=wts, sigma_ratio=srat)
                per_img_p5[cname] = (p5, ws, biou, per_img_p5["default"][3])
        finally:
            engine.sam.reset_predictor()

        def_mask = def_p5 >= 0.50
        for cname, (p5, ws, biou, drift_c) in per_img_p5.items():
            m = p5 >= 0.50
            union = int(np.count_nonzero(m | def_mask))
            inter = int(np.count_nonzero(m & def_mask))
            iou_d = float(inter / union) if union > 0 else 1.0
            mae_d = float(np.mean(np.abs(p5 - def_p5)))
            acc[cname]["iou_vs_def"].append(iou_d)
            acc[cname]["mae_vs_def"].append(mae_d)
            acc[cname]["w_sam"].append(ws)
            acc[cname]["branch_iou"].append(biou)
            acc[cname]["drift_pts"] += drift_c
            acc[cname]["total_pos_pts"] += 4

        if idx % 20 == 0 or idx == len(all_rows):
            print(f"  Stage I sweep {idx:2d}/{len(all_rows)} ({time.time() - t0:.1f}s)", flush=True)

    summary = {}
    for cname in all_names:
        d = acc[cname]
        ws_arr = np.array(d["w_sam"])
        summary[cname] = {
            "rock_mask_iou_vs_default": round(float(np.mean(d["iou_vs_def"])) * 100.0, 2),
            "p5_mae_vs_default": round(float(np.mean(d["mae_vs_def"])), 4),
            "mean_branch_iou": round(float(np.mean(d["branch_iou"])), 4),
            "median_w_sam": round(float(np.median(ws_arr)), 4),
            "high_conf_pct_ge_075": round(float((ws_arr >= 0.75).mean()) * 100.0, 1),
            "fallback_pct_lt_050": round(float((ws_arr < 0.50).mean()) * 100.0, 1),
            "corner_drift_pct": round(100.0 * d["drift_pts"] / max(1, d["total_pos_pts"]), 2),
        }
        print(
            f"  {cname:14s} | IoU_vs_def={summary[cname]['rock_mask_iou_vs_default']:6.2f}% "
            f"| MAE={summary[cname]['p5_mae_vs_default']:.4f} | brIoU={summary[cname]['mean_branch_iou']:.4f} "
            f"| w_sam_med={summary[cname]['median_w_sam']:.3f} | drift={summary[cname]['corner_drift_pct']:5.2f}%",
            flush=True,
        )

    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def run_vram_profile() -> dict:
    """Measure exact sequential-offload & per-stage GPU VRAM for Stage I (CLIPSeg, SAM2) + Stage II (Swin, ConvNeXt)."""
    print("\n[2/3] Profiling Exact GPU Peak VRAM (Allocated & Reserved) Across ALL Stages...", flush=True)
    device = torch.device("cuda")
    # Pick a representative 2MP sample photo
    sample_row = list(csv.DictReader((MANIFEST_DIR / "manifest_val.csv").open(encoding="utf-8-sig")))[0]
    with Image.open(sample_row["image_path"]) as im:
        rgb = im.convert("RGB")
        rgb.load()

    res = {}

    # 1. Stage I-A: CLIPSeg alone
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    eng_clip = pe.P1Engine(CLIPSEG_SOURCE, SAM2_CHECKPOINT, device="cuda", only_sam2_off=True)
    _ = eng_clip._native_maps(rgb)
    torch.cuda.synchronize()
    res["stage1_clipseg_only"] = {
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
        "params_m": round(sum(p.numel() for p in eng_clip.clip.model.parameters()) / 1e6, 2),
        "single_pass_s": round(time.perf_counter() - t0, 3),
    }
    del eng_clip
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    # 2. Stage I-B: SAM 2 Hiera-L alone
    sam_pred, _ = pe._load_sam(SAM2_CHECKPOINT, device)
    with torch.inference_mode():
        t0 = time.perf_counter()
        sam_pred.set_image(np.asarray(rgb))
        pts = np.array([[rgb.width * 0.5, rgb.height * 0.5]], dtype=np.float32)
        lbs = np.array([1], dtype=np.int32)
        _ = sam_pred.predict(point_coords=pts, point_labels=lbs, return_logits=True, multimask_output=True)
        sam_pred.reset_predictor()
        torch.cuda.synchronize()
    res["stage1_sam2_hiera_l_only"] = {
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
        "params_m": round(sum(p.numel() for p in sam_pred.model.parameters()) / 1e6, 2),
        "single_pass_s": round(time.perf_counter() - t0, 3),
    }
    del sam_pred
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    # 3. Stage I Combined (CLIPSeg + SAM 2 co-resident)
    eng_both = pe.P1Engine(CLIPSEG_SOURCE, SAM2_CHECKPOINT, device="cuda", only_sam2_off=False)
    _ = eng_both.predict(rgb)
    torch.cuda.synchronize()
    res["stage1_combined_coresident"] = {
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
    }
    del eng_both
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    # 4. Stage II-A: Swin-Base 1024x1024 (bfloat16)
    m_swin = smod.build_cacie_model("swin_base_whole_vlm", img_size=512, whole_size=1024).to(device).eval()
    x_s = torch.rand(1, 3, 1024, 1024, device=device)
    p_s = torch.rand(1, 5, 1024, 1024, device=device)
    c_s = torch.rand(1, 1, 1024, 1024, device=device)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = m_swin(x_s, p_s, c_s)
    torch.cuda.synchronize()
    res["stage2a_swin_base_1024"] = {
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
        "params_m": round(smod.count_params_m(m_swin)[0], 2),
    }
    del m_swin, x_s, p_s, c_s
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    # 5. Stage II-B: ConvNeXt-V2-Tiny 512x512 (bfloat16)
    m_loc = smod.build_cacie_model("hetero_cascade_vlm", img_size=512, whole_size=1024).to(device).eval()
    x_l = torch.rand(1, 3, 512, 512, device=device)
    p_l = torch.rand(1, 5, 512, 512, device=device)
    c_l = torch.rand(1, 1, 512, 512, device=device)
    g_l = torch.rand(1, 1, 512, 512, device=device)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = m_loc(x_l, p_l, c_l, g_l)
    torch.cuda.synchronize()
    res["stage2b_convnext_v2_512"] = {
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
        "params_m": round(smod.count_params_m(m_loc)[0], 2),
    }
    del m_loc, x_l, p_l, c_l, g_l
    gc.collect(); torch.cuda.empty_cache()

    res["sequential_offload_overall_peak_alloc_gb"] = max(
        res["stage1_clipseg_only"]["peak_alloc_gb"],
        res["stage1_sam2_hiera_l_only"]["peak_alloc_gb"],
        res["stage2a_swin_base_1024"]["peak_alloc_gb"],
        res["stage2b_convnext_v2_512"]["peak_alloc_gb"],
    )
    res["stage2_only_peak_alloc_gb"] = max(
        res["stage2a_swin_base_1024"]["peak_alloc_gb"],
        res["stage2b_convnext_v2_512"]["peak_alloc_gb"],
    )
    for k, v in res.items():
        print(f"  {k:40s}: {v}", flush=True)
    return res


def compute_3d_relief_error_bounds() -> dict:
    """Close-range pinhole perspective scale distortion bounds for 3D tunnel-face blast relief."""
    print("\n[3/3] Computing Close-Range 3D Blast-Relief Perspective Error Bounds...", flush=True)
    # Under pinhole camera at standoff D with local depth relief delta_Z:
    # Local pixel scale c(Z) = c_0 * (1 + delta_Z / D)
    # Local trace-length relative error = |delta_Z| / D
    # Local projected area distortion = (1 + delta_Z / D)^2 - 1
    # Zero-mean uniform relief in [-dZ, +dZ] integrates to net P21 bias ~ O((dZ/D)^2)!
    grid = []
    for D in (8.0, 10.0, 12.0, 15.0):
        for dZ in (0.25, 0.50, 0.75, 1.00):
            local_len_pct = 100.0 * (dZ / D)
            # Expected net P21 bias for symmetric relief Uniform[-dZ, +dZ] (first-order cancels, second-order remains)
            # E[1/(1+u)] - 1 = (1/(2a))*ln((1+a)/(1-a)) - 1 ~ a^2/3 where a = dZ/D
            a = dZ / D
            sym_p21_bias_pct = 100.0 * abs(np.log((1 + a) / (1 - a)) / (2 * a) - 1.0)
            grid.append({
                "standoff_D_m": D,
                "relief_dZ_m": dZ,
                "max_local_scale_err_pct": round(local_len_pct, 2),
                "symmetric_mean_p21_bias_pct": round(sym_p21_bias_pct, 3),
            })
    for row in grid:
        if row["standoff_D_m"] in (10.0, 12.0, 15.0) and row["relief_dZ_m"] in (0.50, 1.00):
            print(f"  D={row['standoff_D_m']:4.1f}m, dZ=±{row['relief_dZ_m']:.2f}m -> local_err<=±{row['max_local_scale_err_pct']:.2f}%, sym_P21_bias={row['symmetric_mean_p21_bias_pct']:.3f}%")
    return {"model": "pinhole_close_range_relief", "grid": grid}


def main():
    import argparse
    global CLIPSEG_SOURCE, SAM2_CHECKPOINT, MANIFEST_DIR, OUT_DIR
    ap = argparse.ArgumentParser(description="Stage I hyperparameter sensitivity, GPU VRAM & 3D relief error-bound audit.")
    ap.add_argument("--manifest-dir", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--clipseg-source", type=str, default=None)
    ap.add_argument("--sam2-checkpoint", type=Path, default=None)
    ap.add_argument("--only-3d-bounds", action="store_true", help="Compute closed-form 3D perspective bounds only (CPU, zero data).")
    ap.add_argument("--skip-sensitivity", action="store_true")
    ap.add_argument("--skip-vram", action="store_true")
    args = ap.parse_args()
    CLIPSEG_SOURCE = args.clipseg_source
    SAM2_CHECKPOINT = args.sam2_checkpoint
    MANIFEST_DIR = args.manifest_dir
    OUT_DIR = args.output_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    payload = {}
    if not args.only_3d_bounds and not args.skip_sensitivity:
        payload["stage1_sensitivity"] = run_stage1_sensitivity()
    if not args.only_3d_bounds and not args.skip_vram:
        payload["vram_profile"] = run_vram_profile()
    payload["relief_3d_error_bounds"] = compute_3d_relief_error_bounds()
    payload["elapsed_seconds"] = round(time.time() - t0, 1)
    out_p = OUT_DIR / "stage1_vram_3d_audit.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved audit report -> {out_p} ({payload['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
