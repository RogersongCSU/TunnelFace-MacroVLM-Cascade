"""Check prepared public benchmark manifests against the release splits using only the standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("train", "val", "test")
DATASETS = ("geocrack", "s2ds", "deepcrack")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.digest()


def verify(dataset: str, output_root: Path, splits_dir: Path) -> None:
    expected = read_csv(splits_dir / f"{dataset}_splits.csv")
    seen = {}
    counts = []
    directory = output_root / "manifests" / dataset
    for part in PARTS:
        records = read_csv(directory / f"manifest_{part}.csv")
        pairs = sorted((r["sample_id"], Path(r["image_relpath"]).name)
                       for r in expected if r["split"] == part)
        actual = sorted((r["sample_id"], Path(r["image_path"]).name) for r in records)
        if actual != pairs or not pairs or len({x[0] for x in pairs}) != len(pairs):
            raise ValueError(f"{dataset}/{part}: empty, duplicate or mismatched manifest entries")
        counts.append(len(records))
        for row in records:
            image = directory / row["image_path"]
            if not (directory / row["mask_path"]).is_file():
                raise FileNotFoundError(f"Missing mask in {dataset}/{part} for {row['sample_id']}")
            key = digest(image)
            other = seen.setdefault(key, part)
            if other != part:
                raise ValueError(f"{dataset}: identical image bytes in {other} and {part} for {row['sample_id']}")
    if sum(counts) != len(expected):
        raise ValueError(f"Unknown split in {dataset}")
    print(f"{dataset}: train/val/test {'/'.join(map(str, counts))}, no byte-identical images across splits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="all", choices=(*DATASETS, "all"))
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/benchmarks")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    args = parser.parse_args()
    for dataset in (DATASETS if args.dataset == "all" else [args.dataset]):
        verify(dataset, args.output_root.resolve(), args.splits_dir)


if __name__ == "__main__":
    main()
