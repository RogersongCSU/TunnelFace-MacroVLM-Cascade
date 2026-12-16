"""Vectorize a fracture mask and measure projected 2D geometry on its image grid."""
from __future__ import annotations

import argparse
import json
import math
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


def mask_values(path: Path) -> np.ndarray:
    """Read binary 0/1 and 0/255 rasters or a grayscale probability map."""
    with Image.open(path) as im:
        raw = np.asarray(im.convert("L"), dtype=np.float32)
    return raw if raw.max() <= 1 else raw / 255.0


def polylines_to_geojson(poly_result: dict, scale_m_per_px: float | None = None) -> dict:
    """Use image pixel coordinates and optionally include calibrated length properties."""
    features = []
    for pl in poly_result["polylines"]:
        coords_px = pl["nodes_xy"]
        props = {
            "polyline_id": pl["polyline_id"],
            "component_id": pl["component_id"],
            "is_closed": pl["is_closed"],
            "arc_length_px": float(pl["arc_length_px"]),
            "chord_length_px": float(pl["chord_length_px"]),
            "orientation_deg": float(pl["orientation_deg"]),
            "orientation_basis": pl["orientation_basis"],
            "node_count": int(pl["node_count"]),
        }
        if scale_m_per_px is not None:
            props["arc_length_m"] = props["arc_length_px"] * scale_m_per_px
            props["chord_length_m"] = props["chord_length_px"] * scale_m_per_px
        # A single pixel can be retained by setting --min-length-px to zero.
        geometry = ({"type": "Point", "coordinates": coords_px[0]} if len(coords_px) == 1
                    else {"type": "LineString", "coordinates": coords_px})
        features.append({"type": "Feature", "geometry": geometry, "properties": props})
    return {"type": "FeatureCollection", "features": features}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage III sparse CSR polyline vectorization and 2D geology.")
    ap.add_argument("--mask", type=Path, required=True, help="Fracture mask or grayscale probability image.")
    ap.add_argument("--threshold", type=float, default=0.5, help="Threshold on the normalized fracture mask.")
    rock = ap.add_mutually_exclusive_group()
    rock.add_argument("--prior-npz", type=Path, help="Stage I cache with priors array of shape [5, H, W].")
    rock.add_argument("--rock-mask", type=Path, help="Binary bare-rock mask of the same field of view.")
    ap.add_argument("--rock-threshold", type=float, default=0.50, help="Threshold on prior channel 5.")
    ap.add_argument("--min-length-px", type=float, default=3.0, help="Minimum arc length for export.")
    ap.add_argument("--rdp-epsilon-px", type=float, default=2.0, help="Polyline simplification tolerance.")
    ap.add_argument("--scale-m-per-px", type=float, help="Uniform scale in metres per pixel.")
    ap.add_argument("--span-m", type=float, help="Known tunnel span in metres. Requires --span-px.")
    ap.add_argument("--span-px", type=float, help="Length of that same span on the input mask in pixels.")
    ap.add_argument("--output-prefix", type=Path, required=True, help="Output prefix for .json and .geojson.")
    args = ap.parse_args(argv)
    for value in (args.threshold, args.rock_threshold):
        if not 0 <= value <= 1:
            ap.error("Thresholds must be in [0, 1].")
    if any(not math.isfinite(x) or x < 0 for x in (args.min_length_px, args.rdp_epsilon_px)):
        ap.error("Minimum length and simplification tolerance must be finite and nonnegative.")
    if (args.span_m is None) != (args.span_px is None):
        ap.error("Provide both --span-m and --span-px.")
    if args.span_m is not None:
        if args.scale_m_per_px is not None:
            ap.error("Use either --scale-m-per-px or the pair --span-m and --span-px.")
        if any(not math.isfinite(v) or v <= 0 for v in (args.span_m, args.span_px)):
            ap.error("Both span measurements must be finite and positive.")
        args.scale_m_per_px = args.span_m / args.span_px
    c = args.scale_m_per_px
    if c is not None and (not math.isfinite(c) or c <= 0):
        ap.error("The image scale must be finite and positive.")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = perf_counter()
    pred_mask = mask_values(args.mask) >= args.threshold
    h, w = pred_mask.shape
    skel = skeletonize(pred_mask)
    poly_res = skeleton_polylines(skel, min_length_px=args.min_length_px, epsilon_px=args.rdp_epsilon_px)
    geom = skeleton_geometry(skel)

    rock_mask = None
    if args.rock_mask is not None:
        rm = mask_values(args.rock_mask)
        if rm.shape != (h, w):
            rm = cv2.resize(rm, (w, h), interpolation=cv2.INTER_NEAREST)
        rock_mask = rm >= 0.5
    elif args.prior_npz is not None:
        with np.load(args.prior_npz, allow_pickle=False) as z:
            prior = z["priors"]
            if prior.ndim != 3 or prior.shape[0] != 5 or min(prior.shape[1:]) < 1:
                raise ValueError("Expected Stage I priors of shape [5, H, W].")
            p5 = prior[4].astype(np.float32)
        if not np.isfinite(p5).all() or p5.min() < 0 or p5.max() > 1:
            raise ValueError("Stage I channel 5 must contain finite probabilities in [0, 1].")
        p5_full = cv2.resize(p5, (w, h), interpolation=cv2.INTER_LINEAR)
        rock_mask = p5_full >= args.rock_threshold

    # Compute statistics on all original skeleton edges, before filtering or simplification.
    image_area = h * w
    p21_whole = geom["arc_length_px"] / image_area
    stats = {
        "image_width": w,
        "image_height": h,
        "image_area_px2": image_area,
        "skeleton_pixels": geom["skeleton_pixels"],
        "polyline_count": poly_res["polyline_count"],
        "retained_arc_length_px": poly_res["retained_arc_length_px"],
        "total_arc_length_px": geom["arc_length_px"],
        "p21_whole_px_inv": p21_whole,
        "orientation_histogram": geom["orientation_histogram"],
    }

    if rock_mask is not None:
        rock_area = int(np.count_nonzero(rock_mask))
        rock_arc = skeleton_arc_length_in_region(skel, rock_mask)
        p21_rock = rock_arc / rock_area if rock_area else None
        stats.update({
            "rock_area_px2": rock_area,
            "rock_area_fraction": rock_area / image_area,
            "rock_arc_length_px": rock_arc,
            "p21_rock_px_inv": p21_rock,
            "dilution_correction_factor": p21_rock / p21_whole if rock_area and p21_whole else None,
        })

    c = args.scale_m_per_px
    if c is not None:
        if args.span_m is not None:
            stats.update(span_m=args.span_m, span_px=args.span_px)
        stats["scale_m_per_px"] = c
        stats["image_area_m2"] = image_area * c * c
        stats["total_arc_length_m"] = geom["arc_length_px"] * c
        stats["p21_whole_m_inv"] = p21_whole / c
        if rock_mask is not None:
            stats["rock_area_m2"] = rock_area * c * c
            stats["rock_arc_length_m"] = rock_arc * c
            stats["p21_rock_m_inv"] = p21_rock / c if p21_rock is not None else None

    stats["elapsed_seconds"] = round(perf_counter() - t0, 4)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    stats_path = Path(f"{args.output_prefix}.json")
    geojson_path = Path(f"{args.output_prefix}.geojson")
    stats_path.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
    geojson_path.write_text(
        json.dumps(polylines_to_geojson(poly_res, c), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Saved 2D geological statistics -> {stats_path}")
    print(f"Saved image-space features ({poly_res['polyline_count']} total) -> {geojson_path}")
    print(f"Elapsed: {stats['elapsed_seconds']:.3f}s")


if __name__ == "__main__":
    main()
