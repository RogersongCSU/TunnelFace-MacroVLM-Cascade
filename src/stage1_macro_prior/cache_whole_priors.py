"""Batch builder for Stage I 5-channel macro spatial prior caches (.npz, float16).

Reads either a manifest CSV (with columns `sample_id,image_path`) or a directory of images,
and writes compressed `.npz` caches containing:
  - `priors`   : [5, H_cache, W_cache] float16 in [0, 1]
  - `metadata` : JSON string with domain, dimensions, w_sam, area_ratio, branch_iou, elapsed_seconds
"""
from __future__ import annotations

import argparse
import csv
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

import numpy as np
from PIL import Image

from domain_prior_builder import DOMAIN_PROMPTS, DomainMacroPriorEngine
from p1_engine import P1Engine


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_inputs(input_path: Path, data_root: Path | None = None) -> list[tuple[str, Path]]:
    if input_path.is_file() and input_path.suffix.lower() == ".csv":
        items: list[tuple[str, Path]] = []
        with input_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                sid = (row.get("sample_id") or row.get("source_id") or Path(row["image_path"]).stem).strip()
                img_p = Path(row["image_path"])
                if not img_p.is_absolute():
                    img_p = (data_root or input_path.parent) / img_p
                items.append((sid, img_p))
        return items
    if input_path.is_dir():
        return [
            (p.stem, p)
            for p in sorted(input_path.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
    if input_path.is_file():
        return [(input_path.stem, input_path)]
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build Stage I 5-channel VLM + SAM 2 macro spatial priors.")
    ap.add_argument("--input", type=Path, required=True, help="Image file, image directory, or manifest CSV.")
    ap.add_argument("--data-root", type=Path, default=None, help="Base folder for relative paths in manifest CSV.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory to save float16 .npz prior files.")
    ap.add_argument("--domain", default="tunnel_face", choices=tuple(DOMAIN_PROMPTS.keys()))
    ap.add_argument(
        "--engine",
        default="auto",
        choices=("auto", "domain", "tunnel_exact"),
        help="Auto uses native-grid tunnel prompts for tunnel_face and domain prompts elsewhere.",
    )
    ap.add_argument("--clipseg-source", type=str, default=None, help="HF repo ID or local CLIPSeg directory.")
    ap.add_argument("--sam2-checkpoint", type=Path, default=None, help="Path to sam2_hiera_large.pt or SAM 2 asset dir.")
    ap.add_argument("--no-sam2", action="store_true", help="Disable SAM 2 refinement (CLIPSeg margin fallback only).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    if args.engine == "auto":
        args.engine = "tunnel_exact" if args.domain == "tunnel_face" else "domain"
    if args.engine == "tunnel_exact" and args.domain != "tunnel_face":
        ap.error("--engine tunnel_exact requires --domain tunnel_face")
    cache_spec = dict(engine=args.engine, domain=args.domain, sam2_enabled=not args.no_sam2)
    items = collect_inputs(args.input, args.data_root)
    if not items:
        ap.error("No images found in input")
    seen = set()
    for sid, image in items:
        if not sid or sid in {".", ".."} or any(c in sid for c in "/\\:") or sid.casefold() in seen:
            ap.error(f"Expected unique, filename-safe sample IDs, got {sid!r}")
        seen.add(sid.casefold())
        if not image.is_file():
            ap.error(f"Input image not found: {image}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.engine == "tunnel_exact":
        engine = P1Engine(
            clipseg_source=args.clipseg_source,
            sam2_source=args.sam2_checkpoint,
            device=args.device,
            only_sam2_off=args.no_sam2,
        )
    else:
        engine = DomainMacroPriorEngine(
            domain=args.domain,
            clipseg_source=args.clipseg_source,
            sam2_checkpoint=args.sam2_checkpoint,
            device=args.device,
            use_sam2=not args.no_sam2,
        )

    w_sam_list: list[float] = []
    for idx, (sid, img_path) in enumerate(items, 1):
        out_npz = args.output_dir / f"{sid}.npz"
        if out_npz.is_file() and not args.overwrite:
            with np.load(out_npz, allow_pickle=False) as z:
                m = json.loads(str(z["metadata"]))
            if any(m.get(k) != v for k, v in cache_spec.items()):
                raise ValueError(f"Cache settings missing or incompatible in {out_npz.name}. "
                                 "Choose a new output directory or use --overwrite to rebuild.")
            w_sam_list.append(float(m.get("w_sam", 0.0)))
            continue
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        if args.engine == "tunnel_exact":
            priors, meta, _ = engine.predict(rgb, return_qa=False)
        else:
            priors, meta = engine.predict(rgb)
        meta.update(cache_spec)
        np.savez_compressed(out_npz, priors=priors, metadata=json.dumps(meta, ensure_ascii=False))
        w_sam_list.append(float(meta.get("w_sam", 0.0)))
        print(
            f"[{idx:03d}/{len(items)}] {sid} ({rgb.width}x{rgb.height}) "
            f"w_sam={meta.get('w_sam', 0.0):.3f} -> {out_npz.name}",
            flush=True,
        )

    if w_sam_list:
        arr = np.asarray(w_sam_list, dtype=np.float64)
        print(
            f"Completed {len(arr)} priors in {args.output_dir} | "
            f"w_sam median={np.median(arr):.3f}, mean={np.mean(arr):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
