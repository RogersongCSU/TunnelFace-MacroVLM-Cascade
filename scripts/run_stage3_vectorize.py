"""CLI Entrypoint: Stage III Sparse CSR Polyline Vectorization & 2D Geological Quantification.

Given a binary/probability crack mask (and optionally a Stage I `.npz` prior or bare-rock mask
plus a physical pixel scale `c` in m/px or tunnel span in meters), performs:
  1. Morphological skeletonization & sparse foreground CSR graph splitting (`skeleton_polylines_v2.py`),
  2. Loop-protected Ramer-Douglas-Peucker polyline simplification,
  3. Standardized GeoJSON + JSON export (ready for DIPS / UnWedge / GIS),
  4. 2D geological statistics: whole-image P21, bare-rock de-diluted P21_rock, orientation
     histogram (10-deg bins), and trace-length summary (with optional physical meter conversion).

Example:
    python scripts/run_stage3_vectorize.py \
        --mask ./pred_mask.png \
        --prior-npz ./priors/sample.npz \
        --scale-m-per-px 0.0045 \
        --output-prefix ./outputs/sample_fractures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (SRC_DIR, SRC_DIR / "stage3_geology"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from skeleton_polylines_v2 import skeleton_polylines
from stitched_metrics_v2 import skeleton_arc_length_in_region, skeleton_geometry


def polylines_to_geojson(poly_result: dict, scale_m_per_px: float | None = None) -> dict:
    features = []
    for pl in poly_result["polylines"]:
        coords_px = pl["nodes_xy"]
        props = {
            "polyline_id": pl["polyline_id"],
            "component_id": pl["component_id"],
            "is_closed": pl["is_closed"],
            "arc_length_px": round(float(pl["arc_length_px"]), 3),
            "chord_length_px": round(float(pl["chord_length_px"]), 3),
            "orientation_deg": round(float(pl["orientation_deg"]), 2),
            "node_count": int(pl["node_count"]),
        }
        if scale_m_per_px is not None:
            props["arc_length_m"] = round(float(pl["arc_length_px"]) * scale_m_per_px, 4)
            props["chord_length_m"] = round(float(pl["chord_length_px"]) * scale_m_per_px, 4)
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": coords_px,
            },
            "properties": props,
        })
    return {"type": "FeatureCollection", "features": features}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Stage III sparse CSR polyline vectorization & 2D geology report.")
    ap.add_argument("--mask", type=Path, required=True, help="Binary or grayscale probability mask image.")
    ap.add_argument("--threshold", type=float, default=0.5, help="Threshold in [0, 1] applied to normalized mask.")
    ap.add_argument("--prior-npz", type=Path, default=None, help="Optional Stage I .npz prior (channel 5 = P_rock).")
    ap.add_argument("--rock-mask", type=Path, default=None, help="Optional binary bare-rock mask image.")
    ap.add_argument("--rock-threshold", type=float, default=0.50, help="Threshold for Stage I P_rock channel.")
    ap.add_argument("--min-length-px", type=float, default=3.0, help="Minimum polyline arc length in pixels.")
    ap.add_argument("--rdp-epsilon-px", type=float, default=2.0, help="RDP simplification tolerance in pixels.")
    ap.add_argument("--scale-m-per-px", type=float, default=None, help="Optional uniform physical scale c (m/px).")
    ap.add_argument("--output-prefix", type=Path, required=True, help="Output prefix for .json and .geojson.")
    args = ap.parse_args(argv)

    t0 = perf_counter()
    raw = np.array(Image.open(args.mask).convert("L"), copy=True).astype(np.float32) / 255.0
    pred_mask = raw >= float(args.threshold)
    h, w = pred_mask.shape

    skel = skeletonize(pred_mask) if np.any(pred_mask) else np.zeros((h, w), dtype=bool)
    poly_res = skeleton_polylines(skel, min_length_px=args.min_length_px, epsilon_px=args.rdp_epsilon_px)
    geom = skeleton_geometry(skel)

    rock_mask = None
    if args.rock_mask is not None:
        rm = np.array(Image.open(args.rock_mask).convert("L"), copy=True)
        if rm.shape != (h, w):
            rm = cv2.resize(rm, (w, h), interpolation=cv2.INTER_NEAREST)
        rock_mask = rm > 127
    elif args.prior_npz is not None:
        with np.load(args.prior_npz, allow_pickle=False) as z:
            p5 = z["priors"][4].astype(np.float32)
        p5_full = cv2.resize(p5, (w, h), interpolation=cv2.INTER_LINEAR)
        rock_mask = p5_full >= float(args.rock_threshold)

    total_area_px = h * w
    p21_whole_px = float(geom["arc_length_px"] / total_area_px)
    stats = {
        "image_width": w,
        "image_height": h,
        "skeleton_pixels": geom["skeleton_pixels"],
        "polyline_count": poly_res["polyline_count"],
        "total_arc_length_px": round(float(geom["arc_length_px"]), 3),
        "p21_whole_px_inv": p21_whole_px,
        "orientation_histogram": geom["orientation_histogram"],
    }

    if rock_mask is not None and int(np.count_nonzero(rock_mask)) > 0:
        rock_area_px = int(np.count_nonzero(rock_mask))
        rock_arc_px = skeleton_arc_length_in_region(skel, rock_mask)
        p21_rock_px = float(rock_arc_px / rock_area_px)
        stats.update({
            "rock_area_fraction": round(rock_area_px / total_area_px, 4),
            "rock_arc_length_px": round(float(rock_arc_px), 3),
            "p21_rock_px_inv": p21_rock_px,
            "dilution_correction_factor": round(p21_rock_px / max(p21_whole_px, 1e-12), 3),
        })

    if args.scale_m_per_px is not None and args.scale_m_per_px > 0:
        c = float(args.scale_m_per_px)
        stats["scale_m_per_px"] = c
        stats["total_arc_length_m"] = round(float(geom["arc_length_px"]) * c, 4)
        stats["p21_whole_m_inv"] = round(p21_whole_px / c, 4)
        if "p21_rock_px_inv" in stats:
            stats["p21_rock_m_inv"] = round(stats["p21_rock_px_inv"] / c, 4)

    stats["elapsed_seconds"] = round(perf_counter() - t0, 4)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_prefix.with_suffix(".json")
    geojson_path = args.output_prefix.with_suffix(".geojson")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    geojson_path.write_text(
        json.dumps(polylines_to_geojson(poly_res, args.scale_m_per_px), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved 2D geological statistics -> {stats_path}")
    print(f"Saved standardized GeoJSON polylines ({poly_res['polyline_count']} traces) -> {geojson_path}")
    print(f"Elapsed: {stats['elapsed_seconds']:.3f}s")


if __name__ == "__main__":
    main()
