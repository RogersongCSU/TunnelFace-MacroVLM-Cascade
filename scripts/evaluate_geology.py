"""Evaluate fracture traces against manual fracture and bare-rock masks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stage3_geology.paired_geology import aggregate, evaluate_pair


MASKS = ("pred_mask", "gt_mask", "auto_rock", "manual_rock")


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError(f"{path.name} must be a single-channel mask")
    if arr.dtype != bool:
        # Reject probability maps and multi-class masks instead of silently thresholding.
        peak = int(arr.max())
        if peak not in (0, 1, 255) or np.any((arr != 0) & (arr != peak)):
            raise ValueError(f"{path.name} must be binary with labels 0/1 or 0/255")
    return arr.astype(bool, copy=False)


def evaluate_manifest(path: Path) -> list[dict]:
    rows = []
    reference_paths = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", *MASKS}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Required columns: " + ", ".join(sorted(required)))
        for row in reader:
            if any(not (row[k] or "").strip() for k in required):
                raise ValueError(f"Missing ID or mask path in CSV line {reader.line_num}")
            sid = row["sample_id"].strip()
            seed = (row.get("seed") or "").strip() or "single"
            files = {k: (path.parent / row[k].strip()).resolve() for k in MASKS}
            refs = files["gt_mask"], files["manual_rock"]
            if reference_paths.setdefault(sid, refs) != refs:
                raise ValueError(f"Reference mask paths differ between seeds for {sid}")
            try:
                data = evaluate_pair(**{k: read_mask(f) for k, f in files.items()})
            except (OSError, ValueError) as exc:
                raise ValueError(f"Invalid inputs for {sid}, seed {seed}: {exc}") from exc
            rows.append({"sample_id": sid, "seed": seed, **data})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV with sample_id, optional seed, " + ", ".join(MASKS))
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Destination for per_run.csv, per_image.csv and summary.json")
    args = parser.parse_args(argv)
    runs = evaluate_manifest(args.manifest)
    images, summary = aggregate(runs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("per_run.csv", runs), ("per_image.csv", images)):
        with (args.output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    dest = args.output_dir / "summary.json"
    dest.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Evaluated {len(images)} images, {len(runs)} runs. Summary saved to {dest}")


if __name__ == "__main__":
    main()
