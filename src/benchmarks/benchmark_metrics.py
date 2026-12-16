"""Unified CACIE-Grade Evaluation Metrics for Multi-Domain Crack & Fracture Benchmarks.

Computes:
  - Binary macro/micro mIoU, foreground IoU (FgIoU), Dice/F1, Precision, Recall
  - Standard crack-community ODS (Optimal Dataset Scale F1), OIS (Optimal Image Scale F1), AIU (Average IoU)
  - Centerline topological F1 (CL_1.0, 1.0% image diagonal tolerance via stitched_metrics_v2)
  - Background / Non-Rock / Ground-Truth Clutter FP density (per mille, ‰)
  - 10,000-iteration paired permutation test & 95% paired bootstrap CI
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_SRC_DIR = _Path(__file__).resolve().parents[1]
for _sub in (_SRC_DIR, _SRC_DIR / 'stage1_macro_prior', _SRC_DIR / 'stage2_hetero_cascade', _SRC_DIR / 'stage3_geology', _SRC_DIR / 'benchmarks'):
    if str(_sub) not in _sys.path:
        _sys.path.insert(0, str(_sub))

from pathlib import Path
import sys
import numpy as np
from skimage.morphology import skeletonize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMPL_DIR = PROJECT_ROOT / "implementation_v2"
if str(IMPL_DIR) not in sys.path:
    sys.path.insert(0, str(IMPL_DIR))

import stitched_metrics_v2 as sm  # noqa: E402

SWEEP_THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def _bin_counts(pred_b: np.ndarray, gt_b: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.count_nonzero(pred_b & gt_b))
    fp = int(np.count_nonzero(pred_b & (~gt_b)))
    fn = int(np.count_nonzero((~pred_b) & gt_b))
    tn = int(gt_b.size - tp - fp - fn)
    return tp, fp, fn, tn


def _metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    fg_denom = tp + fp + fn
    bg_denom = tn + fp + fn
    fg_iou = (tp / fg_denom) if fg_denom > 0 else 1.0
    bg_iou = (tn / bg_denom) if bg_denom > 0 else 1.0
    miou = 0.5 * (fg_iou + bg_iou)
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
    return {
        "miou": float(miou),
        "fg_iou": float(fg_iou),
        "bg_iou": float(bg_iou),
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
    }


def evaluate_probability_maps(
    probs_by_id: dict[str, np.ndarray],
    photos: list[dict],
    *,
    threshold: float = 0.50,
    compute_sweep: bool = True,
    compute_cl: bool = True,
    clutter_masks_by_id: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[dict, list[dict]]:
    """Evaluate native-resolution predicted probabilities against native ground-truth binary masks.

    Each item in `photos` has keys:
        source_id, mask_orig (uint8 0/1), orig_h, orig_w, optional priors_orig ([5, Hc, Wc])
    """
    per_photo: list[dict] = []
    tot_tp = tot_fp = tot_fn = tot_tn = 0
    cl_mp_sum = cl_mt_sum = cl_pred_sum = cl_gt_sum = 0.0
    nonrock_fp_tot = 0
    nonrock_px_tot = 0

    # Sweep accumulators for ODS / OIS / AIU (over positive-GT images & all images)
    n_thr = len(SWEEP_THRESHOLDS)
    sweep_tp = np.zeros(n_thr, dtype=np.int64)
    sweep_fp = np.zeros(n_thr, dtype=np.int64)
    sweep_fn = np.zeros(n_thr, dtype=np.int64)
    ois_f1_list: list[float] = []
    aiu_img_list: list[float] = []

    # Optional S2DS ground-truth multi-class clutter FP tracking
    gt_clutter_fp: dict[str, int] = {}
    gt_clutter_px: dict[str, int] = {}

    for ph in photos:
        sid = ph["source_id"]
        prob = np.asarray(probs_by_id[sid], dtype=np.float32)
        gt = (np.asarray(ph["mask_orig"]) > 0)
        assert prob.shape == gt.shape, f"Shape mismatch for {sid}: {prob.shape} vs {gt.shape}"

        pred_b = prob >= float(threshold)
        tp, fp, fn, tn = _bin_counts(pred_b, gt)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        tot_tn += tn
        m = _metrics_from_counts(tp, fp, fn, tn)

        # Centerline CL_1.0 (1.0% image diagonal) — exact stitched_metrics_v2 match
        cl_f1 = None
        if compute_cl:
            if np.any(gt) or np.any(pred_b):
                sk_p = skeletonize(pred_b) if np.any(pred_b) else np.zeros_like(pred_b, dtype=bool)
                sk_g = skeletonize(gt) if np.any(gt) else np.zeros_like(gt, dtype=bool)
                cl_summary, _ = sm.centerlines_from_skeletons(sk_p, sk_g)
                m10 = cl_summary["matches"]["1.0pct_diag"]
                cl_f1 = float(m10["f1"]) if m10["f1"] is not None else 0.0
                cl_mp_sum += float(m10["pred_hits"])
                cl_mt_sum += float(m10["truth_hits"])
                cl_pred_sum += float(np.count_nonzero(sk_p))
                cl_gt_sum += float(np.count_nonzero(sk_g))
            else:
                cl_f1 = 1.0

        # Proxy non-rock FP (when 5ch VLM prior is present and non-zero)
        nr_fp = 0
        nr_px = 0
        pri = ph.get("priors_orig")
        if pri is not None and float(np.max(pri[4])) > 0.0:
            import cv2
            p5 = pri[4]
            if p5.shape != gt.shape:
                p5 = cv2.resize(p5.astype(np.float32), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            nr_mask = (p5 < 0.50) & (~gt)
            nr_px = int(np.count_nonzero(nr_mask))
            nr_fp = int(np.count_nonzero(pred_b & nr_mask))
            nonrock_fp_tot += nr_fp
            nonrock_px_tot += nr_px

        # Exact Ground-Truth Clutter FP (e.g., S2DS vegetation/spalling/corrosion/efflorescence)
        row_clutter = {}
        if clutter_masks_by_id is not None and sid in clutter_masks_by_id:
            for cname, cmask in clutter_masks_by_id[sid].items():
                valid_c = cmask & (~gt)
                cpx = int(np.count_nonzero(valid_c))
                cfp = int(np.count_nonzero(pred_b & valid_c))
                gt_clutter_px[cname] = gt_clutter_px.get(cname, 0) + cpx
                gt_clutter_fp[cname] = gt_clutter_fp.get(cname, 0) + cfp
                row_clutter[f"fp_permille_{cname}"] = (1000.0 * cfp / cpx) if cpx > 0 else None

        # Probability sweep for ODS / OIS / AIU
        best_img_f1 = 0.0
        img_ious = []
        if compute_sweep:
            for ti, thr in enumerate(SWEEP_THRESHOLDS):
                pb = prob >= thr
                stp, sfp, sfn, _ = _bin_counts(pb, gt)
                sweep_tp[ti] += stp
                sweep_fp[ti] += sfp
                sweep_fn[ti] += sfn
                denom_f1 = 2 * stp + sfp + sfn
                f1_t = (2.0 * stp / denom_f1) if denom_f1 > 0 else 1.0
                if f1_t > best_img_f1:
                    best_img_f1 = f1_t
                denom_iou = stp + sfp + sfn
                if np.any(gt):
                    img_ious.append((stp / denom_iou) if denom_iou > 0 else 0.0)
            ois_f1_list.append(best_img_f1)
            if img_ious:
                aiu_img_list.append(float(np.mean(img_ious)))

        row = {
            "source_id": sid,
            "source_project": ph.get("source_project", ""),
            "has_gt_crack": int(np.any(gt)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            **m,
            "cl_1_0": cl_f1,
            "nonrock_fp_permille": (1000.0 * nr_fp / nr_px) if nr_px > 0 else None,
            **row_clutter,
        }
        per_photo.append(row)

    micro = _metrics_from_counts(tot_tp, tot_fp, tot_fn, tot_tn)
    pos_rows = [r for r in per_photo if r["has_gt_crack"] == 1]

    summary = {
        "n_images": len(per_photo),
        "n_crack_images": len(pos_rows),
        "threshold": float(threshold),
        "macro_miou": float(np.mean([r["miou"] for r in per_photo])),
        "micro_miou": float(micro["miou"]),
        "macro_fg_iou": float(np.mean([r["fg_iou"] for r in per_photo])),
        "micro_fg_iou": float(micro["fg_iou"]),
        "pos_macro_fg_iou": float(np.mean([r["fg_iou"] for r in pos_rows])) if pos_rows else 0.0,
        "macro_f1": float(np.mean([r["f1"] for r in per_photo])),
        "micro_f1": float(micro["f1"]),
        "pos_macro_f1": float(np.mean([r["f1"] for r in pos_rows])) if pos_rows else 0.0,
        "micro_precision": float(micro["precision"]),
        "micro_recall": float(micro["recall"]),
        "nonrock_fp_permille": (1000.0 * nonrock_fp_tot / nonrock_px_tot) if nonrock_px_tot > 0 else None,
    }

    if compute_cl:
        cl_vals = [r["cl_1_0"] for r in per_photo if r["cl_1_0"] is not None]
        pos_cl_vals = [r["cl_1_0"] for r in pos_rows if r["cl_1_0"] is not None]
        cl_prec = (cl_mp_sum / cl_pred_sum) if cl_pred_sum > 0 else 0.0
        cl_rec = (cl_mt_sum / cl_gt_sum) if cl_gt_sum > 0 else 0.0
        cl_micro = (2.0 * cl_prec * cl_rec / (cl_prec + cl_rec)) if (cl_prec + cl_rec) > 0 else 0.0
        summary["macro_cl_1_0"] = float(np.mean(cl_vals)) if cl_vals else 0.0
        summary["pos_macro_cl_1_0"] = float(np.mean(pos_cl_vals)) if pos_cl_vals else 0.0
        summary["micro_cl_1_0"] = float(cl_micro)

    if compute_sweep:
        ods_f1s = np.where((2 * sweep_tp + sweep_fp + sweep_fn) > 0,
                           2.0 * sweep_tp / np.maximum(1, 2 * sweep_tp + sweep_fp + sweep_fn), 0.0)
        best_ti = int(np.argmax(ods_f1s))
        summary["ods_f1"] = float(ods_f1s[best_ti])
        summary["ods_thr"] = float(SWEEP_THRESHOLDS[best_ti])
        summary["ois_f1"] = float(np.mean(ois_f1_list)) if ois_f1_list else 0.0
        summary["aiu"] = float(np.mean(aiu_img_list)) if aiu_img_list else 0.0

    if gt_clutter_px:
        summary["gt_clutter_fp_permille"] = {
            k: round(1000.0 * gt_clutter_fp[k] / v, 4) if v > 0 else None
            for k, v in sorted(gt_clutter_px.items())
        }

    return summary, per_photo


def paired_permutation_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 42) -> dict:
    """Two-sided exact/Monte-Carlo paired sign-flip permutation test + 95% bootstrap CI on (a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = diff.size
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.count_nonzero(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))

    idx = rng.integers(0, n, size=(n_perm, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_diff": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_value": p_val,
        "wins": int(np.count_nonzero(diff > 1e-9)),
        "ties": int(np.count_nonzero(np.abs(diff) <= 1e-9)),
        "losses": int(np.count_nonzero(diff < -1e-9)),
    }
