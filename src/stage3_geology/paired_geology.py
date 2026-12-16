"""Paired fracture geometry and bare-rock boundary sensitivity at native scale."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, spearmanr
from skimage.morphology import skeletonize

from . import stitched_metrics_v2 as sm


def axial_error(a: float | None, b: float | None) -> float | None:
    """Shortest separation of two undirected axes, in degrees."""
    if a is None or b is None:
        return None
    delta = abs(a - b) % 180.0
    return min(delta, 180.0 - delta)


def _relative(value, reference):
    if value is None or reference is None or reference <= 0:
        return None
    return 100.0 * abs(value / reference - 1.0)


def _measure(mask, manual, auto):
    # Skeletonize before limiting edges to rock. Changing the boundary must
    # neither create new skeleton branches nor bridge an existing gap.
    sk = skeletonize(np.ascontiguousarray(mask, dtype=bool))
    geo = sm.skeleton_geometry(sk)
    lengths = [c["arc_length_px"] for c in geo["components"] if c["arc_length_px"] > 0]
    weights = np.array(geo["orientation_histogram"]["arc_lengths_px"])
    peak = int(weights.argmax()) if weights.sum() else None
    stats = {
        "total_px": geo["arc_length_px"],
        "longest_px": max(lengths, default=0.0),
        "mean_px": float(np.mean(lengths)) if lengths else None,
        "components": len(lengths),
        "dominant_deg": 5 + 10 * peak if peak is not None else None,
        "peak_ties": int(np.count_nonzero(weights == weights[peak])) if peak is not None else 0,
    }
    intensities = [
        sm.ratio(sm.skeleton_arc_length_in_region(sk, rock), np.count_nonzero(rock))
        for rock in (manual, auto)
    ]
    return geo, stats, intensities


def evaluate_pair(pred_mask, gt_mask, auto_rock, manual_rock) -> dict:
    """Evaluate four aligned binary array masks. Intensities are in inverse pixels."""
    masks = [np.asarray(m) for m in (pred_mask, gt_mask, auto_rock, manual_rock)]
    if any(m.ndim != 2 or m.shape != masks[0].shape or not m.size for m in masks):
        raise ValueError("Expected four nonempty 2D arrays of equal shape")
    pred, truth, auto, manual = [m.astype(bool, copy=False) for m in masks]
    g, gs, (a, b) = _measure(truth, manual, auto)
    p, ps, (c, d) = _measure(pred, manual, auto)
    distribution = sm.geology_fidelity(p, g, pred.size)
    result = {
        "manual_area_px": int(np.count_nonzero(manual)),
        "auto_area_px": int(np.count_nonzero(auto)),
        "A": a, "B": b, "C": c, "D": d,
        "boundary_only_pct": _relative(b, a),
        "traces_only_pct": _relative(c, a),
        "joint_pct": _relative(d, a),
        "fixed_prediction_pct": _relative(d, c),
        "fixed_auto_rock_pct": _relative(d, b),
        "axial_error_deg": axial_error(ps["dominant_deg"], gs["dominant_deg"]),
        "orientation_distribution_error": distribution["e_ori"],
    }
    for key in ("total_px", "longest_px", "mean_px", "components"):
        result[key.removesuffix("_px") + "_error_pct"] = _relative(ps[key], gs[key])
    for label, stats in (("gt", gs), ("pred", ps)):
        result.update({label + "_" + name: value for name, value in stats.items()})
    return result


def _correlation(rows, x, y):
    pairs = [(r[x], r[y]) for r in rows if r[x] is not None and r[y] is not None]
    values = {"n": len(pairs), "pearson": None, "spearman": None}
    if len(pairs) >= 2:
        u, v = zip(*pairs)
        if len(set(u)) > 1 and len(set(v)) > 1:
            values.update(pearson=float(pearsonr(u, v)[0]), spearman=float(spearmanr(u, v)[0]))
    return values


def aggregate(rows: list[dict]) -> tuple[list[dict], dict]:
    """Average per-seed errors within each photo, then summarize across photos."""
    groups = defaultdict(dict)
    for row in rows:
        sid, seed = row["sample_id"], row["seed"]
        if seed in groups[sid]:
            raise ValueError(f"Duplicate sample/seed pair: {sid}, {seed}")
        groups[sid][seed] = row
    if not groups:
        raise ValueError("No samples found")
    seeds = set(groups[rows[0]["sample_id"]])
    fields = [k for k in rows[0] if k in ("A", "B", "C", "D") or k.endswith("_pct")
              or k in ("axial_error_deg", "orientation_distribution_error")]
    by_image = []
    for sid, records in sorted(groups.items()):
        if set(records) != seeds:
            raise ValueError(f"Inconsistent set of seeds for {sid}")
        entry = {"sample_id": sid, "n_seeds": len(records)}
        for key in fields:
            vals = [r[key] for r in records.values() if r[key] is not None]
            entry[key] = float(np.mean(vals)) if vals else None
            if len(seeds) > 1:
                entry[key + "_n"] = len(vals)
        by_image.append(entry)
    summary = {
        "n_images": len(by_image),
        "n_runs": len(rows),
        "seeds": sorted(seeds),
        "metrics": {},
        "correlations": {
            "D_vs_A": _correlation(by_image, "D", "A"),
            "D_vs_C": _correlation(by_image, "D", "C"),
        },
    }
    for key in fields:
        valid = [r[key] for r in by_image if r[key] is not None]
        stats = {"n": len(valid), "median": None, "mean": None, "q25": None, "q75": None}
        if valid:
            lo, mid, hi = np.percentile(valid, [25, 50, 75])
            stats.update(median=float(mid), mean=float(np.mean(valid)), q25=float(lo), q75=float(hi))
        if key == "axial_error_deg":
            for limit in (10, 20, 30):
                stats[f"within_{limit}_deg_pct"] = (
                    float(100 * np.mean(np.asarray(valid) <= limit)) if valid else None
                )
        summary["metrics"][key] = stats
    return by_image, summary
