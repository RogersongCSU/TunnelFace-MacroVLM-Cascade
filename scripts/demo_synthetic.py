"""Create synthetic mask pairs and check Stage III without private images or model weights."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from run_stage3_vectorize import main as vectorize


def write_example(folder: Path) -> None:
    # One horizontal and one vertical trace meet at an unambiguous cross.
    pred = np.zeros((160, 256), dtype=np.uint8)
    pred[48, 8:249] = 255
    pred[18:119, 128] = 255
    gt = pred.copy()
    gt[119:131, 128] = 255
    auto = np.zeros_like(pred)
    auto[12:140, 32:224] = 255
    manual = np.zeros_like(pred)
    manual[12:140, 24:232] = 255

    folder.mkdir(parents=True, exist_ok=True)
    record = {"sample_id": "synthetic_cross", "seed": "42"}
    for key, array in (("pred_mask", pred), ("gt_mask", gt), ("auto_rock", auto), ("manual_rock", manual)):
        record[key] = f"{key}.png"
        Image.fromarray(array).save(folder / record[key])
    with (folder / "geology.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        writer.writeheader()
        writer.writerow(record)


def verify(folder: Path) -> None:
    stats = json.loads((folder / "traces.json").read_text(encoding="utf-8"))
    features = json.loads((folder / "traces.geojson").read_text(encoding="utf-8"))["features"]
    # The end pixels define 240 and 100 intervals. The rock mask admits 191 and 100.
    expected = {
        "scale_m_per_px": 12 / 240,
        "total_arc_length_px": 340,
        "total_arc_length_m": 17,
        "rock_area_px2": 192 * 128,
        "rock_area_m2": 61.44,
        "rock_arc_length_px": 291,
        "rock_arc_length_m": 14.55,
        "p21_whole_m_inv": 17 / 102.4,
        "p21_rock_m_inv": 14.55 / 61.44,
    }
    for key, value in expected.items():
        if not math.isclose(stats[key], value, rel_tol=1e-9):
            raise RuntimeError(f"{key} expected {value}, got {stats[key]}")
    if stats["polyline_count"] != 4 or len(features) != 4:
        raise RuntimeError("The synthetic cross should have four branches.")
    if any(f["geometry"]["type"] != "LineString" for f in features):
        raise RuntimeError("All four branches must be lines.")
    if not math.isclose(sum(f["properties"]["arc_length_m"] for f in features), 17):
        raise RuntimeError("Exported branch lengths disagree with the known geometry.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    folder = ap.parse_args().output_dir
    write_example(folder)
    vectorize([
        "--mask", str(folder / "pred_mask.png"),
        "--rock-mask", str(folder / "auto_rock.png"),
        "--span-m", "12", "--span-px", "240",
        "--output-prefix", str(folder / "traces"),
    ])
    verify(folder)
    print("Synthetic Stage III checks passed. The paired evaluation manifest is", folder / "geology.csv")


if __name__ == "__main__":
    main()
