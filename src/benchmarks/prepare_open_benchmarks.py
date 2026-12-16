"""Prepare Fixed Manifests & Stage I VLM+SAM 2 Macro Spatial Priors for GeoCrack, S2DS, and DeepCrack.

Reads the fixed relative split manifests from `splits/`:
  - splits/geocrack_splits.csv  : 31 train / 8 val / 10 test (49 rock outcrops, 12-50 MP)
  - splits/s2ds_splits.csv      : 563 train / 87 val / 93 test (743 concrete images, 1024x1024, 7-class GT clutter)
  - splits/deepcrack_splits.csv : 270 train / 30 val / 237 test (537 close-range crack images, 544x384)

Resolves paths against `--data-root` and writes standardized training manifests + optional float16
5-channel Stage I spatial priors under `--output-root`.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import zipfile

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

import numpy as np
from PIL import Image

from domain_prior_builder import DomainMacroPriorEngine  # noqa: E402

REPO_ROOT = _SRC_DIR.parent
DEFAULT_SPLITS_DIR = REPO_ROOT / "splits"
DEFAULT_DATA_ROOT = REPO_ROOT / "data/open_benchmarks"
DEFAULT_OUT_ROOT = REPO_ROOT / "outputs/benchmarks"


def _build_prior_cache(engine: DomainMacroPriorEngine, records: list[dict], prior_dir: Path) -> None:
    prior_dir.mkdir(parents=True, exist_ok=True)
    ws: list[float] = []
    for i, r in enumerate(records, 1):
        sid = r["sample_id"]
        npz_path = prior_dir / f"{sid}.npz"
        r["prior_path"] = str(npz_path)
        if npz_path.is_file():
            with np.load(npz_path, allow_pickle=False) as z:
                m = json.loads(str(z["metadata"]))
            ws.append(float(m.get("w_sam", 0.0)))
            continue
        with Image.open(r["image_path"]) as im:
            pri, meta = engine.predict(im.convert("RGB"))
        np.savez_compressed(npz_path, priors=pri, metadata=json.dumps(meta))
        ws.append(float(meta["w_sam"]))
        if i <= 5 or i % 25 == 0 or i == len(records):
            print(
                f"  [{engine.domain}] {i:03d}/{len(records)} {sid} "
                f"({meta['source_width']}x{meta['source_height']}) "
                f"w_sam={meta['w_sam']:.3f} {meta['elapsed_seconds']:.2f}s",
                flush=True,
            )
    if ws:
        arr = np.asarray(ws)
        print(
            f"[{engine.domain}] Prior cache ready ({len(ws)} images): "
            f"w_sam median={np.median(arr):.3f}, mean={np.mean(arr):.3f}, "
            f"high(>=0.75)={(arr >= 0.75).sum()}/{len(ws)}",
            flush=True,
        )


def _read_split_csv(csv_path: Path) -> list[dict]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Canonical split manifest missing: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare_geocrack(
    data_root: Path,
    output_root: Path,
    splits_dir: Path,
    *,
    build_priors: bool = True,
    clipseg_source: str | Path | None = None,
    sam2_checkpoint: str | Path | None = None,
    device: str = "cuda",
) -> None:
    geo_root = data_root / "GeoCrack"
    rows_all = _read_split_csv(splits_dir / "geocrack_splits.csv")
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in rows_all:
        ip = geo_root / r["image_relpath"]
        mp = geo_root / r["mask_relpath"]
        if not (ip.is_file() and mp.is_file()):
            raise FileNotFoundError(
                f"Missing GeoCrack file(s): {ip} or {mp}. "
                f"Download GeoCrack into {geo_root}."
            )
        splits[r["split"]].append({
            "sample_id": r["sample_id"],
            "source_project": r["source_group"],
            "image_path": str(ip.resolve()),
            "mask_path": str(mp.resolve()),
            "prior_path": "",
        })

    if build_priors:
        engine = DomainMacroPriorEngine(
            "geocrack",
            clipseg_source=clipseg_source,
            sam2_checkpoint=sam2_checkpoint,
            device=device,
            use_sam2=True,
        )
        for sp in ("train", "val", "test"):
            _build_prior_cache(engine, splits[sp], output_root / "priors/geocrack" / sp)

    out_dir = output_root / "manifests/geocrack"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in splits.items():
        with (out_dir / f"manifest_{sp}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["sample_id", "source_project", "image_path", "mask_path", "prior_path"])
            w.writeheader()
            w.writerows(rows)
    print(
        f"[GeoCrack] Manifests ready: train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}",
        flush=True,
    )


def _locate_s2ds_base(s2_root: Path) -> Path:
    zip_cands = list(s2_root.glob("*.zip"))
    extracted_dir = s2_root / "extracted"
    if not extracted_dir.exists() and zip_cands:
        print(f"[S2DS] Extracting {zip_cands[0].name}...", flush=True)
        extracted_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_cands[0], "r") as zf:
            zf.extractall(extracted_dir)
    for cand in [s2_root, extracted_dir] + (list(extracted_dir.iterdir()) if extracted_dir.is_dir() else []):
        if cand.is_dir() and (cand / "train").is_dir() and (cand / "test").is_dir():
            return cand
    raise FileNotFoundError(f"Could not find S2DS train/val/test folders under {s2_root}")


def prepare_s2ds(
    data_root: Path,
    output_root: Path,
    splits_dir: Path,
    *,
    build_priors: bool = True,
    clipseg_source: str | Path | None = None,
    sam2_checkpoint: str | Path | None = None,
    device: str = "cuda",
) -> None:
    s2_root = data_root / "S2DS"
    base = _locate_s2ds_base(s2_root)
    bin_mask_root = output_root / "masks/s2ds" / "binary_crack_masks"
    cls_mask_root = output_root / "masks/s2ds" / "class_id_masks"

    rows_all = _read_split_csv(splits_dir / "s2ds_splits.csv")
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        (bin_mask_root / sp).mkdir(parents=True, exist_ok=True)
        (cls_mask_root / sp).mkdir(parents=True, exist_ok=True)

    for r in rows_all:
        sp = r["split"]
        sid = r["sample_id"]
        ip = base / r["image_relpath"]
        lp = base / r["label_relpath"]
        if not ip.is_file():
            ip = base / sp / "images" / Path(r["image_relpath"]).name
        if not lp.is_file():
            for alt in (
                base / sp / "labs" / f"{sid}_lab.png",
                base / sp / "labels" / f"{sid}_lab.png",
                base / sp / "masks" / f"{sid}.png",
            ):
                if alt.is_file():
                    lp = alt
                    break
        if not (ip.is_file() and lp.is_file()):
            raise FileNotFoundError(f"Missing S2DS pair for {sid}: {ip} / {lp}")

        bm_path = bin_mask_root / sp / f"{sid}.png"
        cm_path = cls_mask_root / sp / f"{sid}.png"
        if (not bm_path.is_file()) or (not cm_path.is_file()):
            rgb_m = np.array(Image.open(lp).convert("RGB"), copy=True)
            rr, gg, bb = rgb_m[:, :, 0] > 127, rgb_m[:, :, 1] > 127, rgb_m[:, :, 2] > 127
            cls_id = np.zeros(rr.shape, dtype=np.uint8)
            cls_id[rr & gg & bb] = 1           # Crack (255,255,255)
            cls_id[rr & (~gg) & (~bb)] = 2     # Spalling (255,0,0)
            cls_id[rr & gg & (~bb)] = 3        # Corrosion (255,255,0)
            cls_id[(~rr) & gg & bb] = 4        # Efflorescence (0,255,255)
            cls_id[(~rr) & gg & (~bb)] = 5     # Vegetation (0,255,0)
            cls_id[(~rr) & (~gg) & bb] = 6     # Control Point (0,0,255)
            Image.fromarray(cls_id, mode="L").save(cm_path)
            Image.fromarray(((cls_id == 1).astype(np.uint8) * 255), mode="L").save(bm_path)

        splits[sp].append({
            "sample_id": sid,
            "source_project": "S2DS",
            "image_path": str(ip.resolve()),
            "mask_path": str(bm_path.resolve()),
            "multiclass_mask_path": str(cm_path.resolve()),
            "prior_path": "",
        })

    if build_priors:
        engine = DomainMacroPriorEngine(
            "s2ds",
            clipseg_source=clipseg_source,
            sam2_checkpoint=sam2_checkpoint,
            device=device,
            use_sam2=True,
        )
        for sp in ("train", "val", "test"):
            _build_prior_cache(engine, splits[sp], output_root / "priors/s2ds" / sp)

    out_dir = output_root / "manifests/s2ds"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in splits.items():
        with (out_dir / f"manifest_{sp}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["sample_id", "source_project", "image_path", "mask_path", "multiclass_mask_path", "prior_path"],
            )
            w.writeheader()
            w.writerows(rows)
    print(
        f"[S2DS] Manifests ready: train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}",
        flush=True,
    )


def prepare_deepcrack(data_root: Path, output_root: Path, splits_dir: Path) -> None:
    dc_root = data_root / "DeepCrack"
    rows_all = _read_split_csv(splits_dir / "deepcrack_splits.csv")
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in rows_all:
        ip = dc_root / r["image_relpath"]
        mp = dc_root / r["mask_relpath"]
        if not (ip.is_file() and mp.is_file()):
            raise FileNotFoundError(
                f"Missing DeepCrack file(s): {ip} or {mp}. "
                f"Download DeepCrack into {dc_root}."
            )
        splits[r["split"]].append({
            "sample_id": r["sample_id"],
            "source_project": "DeepCrack",
            "image_path": str(ip.resolve()),
            "mask_path": str(mp.resolve()),
            "prior_path": "",
        })

    out_dir = output_root / "manifests/deepcrack"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in splits.items():
        with (out_dir / f"manifest_{sp}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["sample_id", "source_project", "image_path", "mask_path", "prior_path"])
            w.writeheader()
            w.writerows(rows)
    print(
        f"[DeepCrack] Manifests ready: train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Prepare open benchmarks & Stage I priors from canonical split manifests.")
    ap.add_argument("--dataset", required=True, choices=("geocrack", "s2ds", "deepcrack", "all"))
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    ap.add_argument("--clipseg-source", type=str, default=None)
    ap.add_argument("--sam2-checkpoint", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-priors", action="store_true")
    args = ap.parse_args(argv)
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()

    if args.dataset in ("geocrack", "all"):
        prepare_geocrack(
            args.data_root,
            args.output_root,
            args.splits_dir,
            build_priors=not args.no_priors,
            clipseg_source=args.clipseg_source,
            sam2_checkpoint=args.sam2_checkpoint,
            device=args.device,
        )
    if args.dataset in ("s2ds", "all"):
        prepare_s2ds(
            args.data_root,
            args.output_root,
            args.splits_dir,
            build_priors=not args.no_priors,
            clipseg_source=args.clipseg_source,
            sam2_checkpoint=args.sam2_checkpoint,
            device=args.device,
        )
    if args.dataset in ("deepcrack", "all"):
        prepare_deepcrack(args.data_root, args.output_root, args.splits_dir)


if __name__ == "__main__":
    main()
