"""Paired Statistical Significance Testing, Illumination QC, & Native-Res 2D Geological Evaluation.

Implements:
  1. 10,000-iteration two-sided sign-flip paired permutation test + paired bootstrap 95% CI.
  2. RGB-only illumination QC audit (blue/red ratio threshold for narrow-beam LED casts).
  3. Native-resolution 2D geological quantification (`E_P21`, `E_P21_rock`, `E_ori`, `E_len`, `E_geo`)
     using sparse CSR skeletonization (`stitched_metrics_v2.py`).
"""
from __future__ import annotations

import argparse
import json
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
from skimage.morphology import skeletonize

import stitched_metrics_v2 as sm  # noqa: E402


def paired_bootstrap_and_perm(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Exact paired mean diff (a - b), bootstrap 95% CI, and two-sided sign-flip permutation p-value."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 1 or len(a_arr) == 0:
        raise ValueError("Inputs must be non-empty 1D arrays of identical length")
    if n_boot < 1 or not (np.isfinite(a_arr).all() and np.isfinite(b_arr).all()):
        raise ValueError("Provide finite paired values and a positive resampling count")
    diff = a_arr - b_arr
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.abs(perm_means) >= abs(obs) - 1e-12).mean())
    wins = int((diff > 1e-9).sum())
    losses = int((diff < -1e-9).sum())
    return {
        "n_photos": n,
        "mean_diff": round(obs, 5),
        "ci95_lo": round(float(ci_lo), 5),
        "ci95_hi": round(float(ci_hi), 5),
        "perm_p_two_sided": round(p_val, 5),
        "wins": wins,
        "losses": losses,
    }


def rgb_illumination_qc(photos: list[dict], br_thr: float = 1.12) -> list[dict]:
    """RGB-only illumination audit (never accesses ground-truth masks)."""
    out = []
    for ph in photos:
        im = cv2.resize(ph["rgb_orig"], (256, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        rm, gm, bm = float(im[:, :, 0].mean()), float(im[:, :, 1].mean()), float(im[:, :, 2].mean())
        br = bm / max(rm, 1e-4)
        out.append({
            "source_id": ph["source_id"],
            "source_project": ph.get("source_project", "default"),
            "width": int(ph["orig_w"]),
            "height": int(ph["orig_h"]),
            "mean_brightness": round(float(im.mean()), 4),
            "blue_red_ratio": round(br, 4),
            "flagged_blue_led_ood": bool(br > br_thr),
        })
    return out


def eval_geology_from_masks(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    rock_mask: np.ndarray | None = None,
) -> dict:
    """Compute native-resolution scale-invariant 2D geological fidelity metrics on one pair of masks."""
    pred_b = np.asarray(pred_mask, dtype=bool)
    gt_b = np.asarray(gt_mask, dtype=bool)
    if pred_b.shape != gt_b.shape or pred_b.ndim != 2:
        raise ValueError("pred_mask and gt_mask must have identical 2D shape")
    oh, ow = gt_b.shape
    sk_p = skeletonize(pred_b) if np.any(pred_b) else np.zeros((oh, ow), dtype=bool)
    sk_g = skeletonize(gt_b) if np.any(gt_b) else np.zeros((oh, ow), dtype=bool)
    g_p = sm.skeleton_geometry(sk_p)
    g_g = sm.skeleton_geometry(sk_g)

    rock_area = None
    pred_rock_len = None
    gt_rock_len = None
    if rock_mask is not None:
        rk = np.asarray(rock_mask, dtype=bool)
        rock_area = int(np.count_nonzero(rk))
        pred_rock_len = sm.skeleton_arc_length_in_region(sk_p, rk)
        gt_rock_len = sm.skeleton_arc_length_in_region(sk_g, rk)

    return sm.geology_fidelity(
        g_p,
        g_g,
        oh * ow,
        rock_area=rock_area,
        pred_rock_length_px=pred_rock_len,
        truth_rock_length_px=gt_rock_len,
    )


def compare_per_photo_json(
    json_a: Path,
    json_b: Path,
    *,
    metric: str = "miou",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Compare two `per_photo_test_cal.json` files produced by `run_cacie_benchmark.py`."""
    if metric == "binary_miou":
        metric = "miou"

    def read_scores(path: Path) -> dict[str, float]:
        scores = {}
        for row in json.loads(path.read_text(encoding="utf-8-sig")):
            sid = str(row.get("source_id") or "").strip()
            if not sid or sid in scores:
                raise ValueError(f"Missing or duplicate source_id in {path.name}: {sid!r}")
            key = "binary_miou" if metric == "miou" and "miou" not in row else metric
            if key not in row or row[key] is None:
                raise ValueError(f"Missing metric {metric!r} for {sid!r} in {path.name}")
            scores[sid] = float(row[key])
        return scores

    rows_a, rows_b = read_scores(json_a), read_scores(json_b)
    if not rows_a or rows_a.keys() != rows_b.keys():
        raise ValueError("Paired tests require identical, non-empty sets of source_id values")
    common = sorted(rows_a)
    vals_a = np.array([rows_a[k] for k in common], dtype=np.float64)
    vals_b = np.array([rows_b[k] for k in common], dtype=np.float64)
    res = paired_bootstrap_and_perm(vals_a, vals_b, n_boot=n_boot, seed=seed)
    res["metric"] = metric
    res["mean_a"] = round(float(vals_a.mean()), 5)
    res["mean_b"] = round(float(vals_b.mean()), 5)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paired permutation & bootstrap significance test between two runs.")
    ap.add_argument("--json-a", type=Path, required=True, help="Proposed model per_photo_test_cal.json.")
    ap.add_argument("--json-b", type=Path, required=True, help="Baseline model per_photo_test_cal.json.")
    ap.add_argument("--metric", default="miou", help="Metric key to compare (default: miou, also accepts binary_miou).")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    res = compare_per_photo_json(args.json_a, args.json_b, metric=args.metric, n_boot=args.n_boot, seed=args.seed)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
