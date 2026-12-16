"""Train and evaluate nested five-fold tunnel-face models on user-provided data.

The outer test sets partition the supplied image IDs. Checkpoint and decision
parameters are selected using the inner validation images of each fold.
See docs/tunnel_cv.md for manifest format, data assumptions and commands.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from _paths import bootstrap_paths

bootstrap_paths()

import cv2
from PIL import Image
import torch
from torch.utils.data import DataLoader

import run_cacie_benchmark as rcb
import sota_models as smod
from cascade_v4 import ConvNeXtLocalFiLMNet
from dualscale_v3 import FastDualScaleLoss, seed_all
from train_stage2_cascade import ModelEMA, build_llrd_param_groups
from eval_paired_stats import paired_bootstrap_and_perm, eval_geology_from_masks

CV_OUT_ROOT = Path("outputs/tunnel_cv")
SAM2_CHECKPOINT = None

TUNNEL_CFG = dict(
    canon_max_long=1536,
    whole_size=1024,
    crop_size=512,
    stride=256,
    epochs=55,
    whole_epochs=55,
    batch_size=2,
    grad_accum=2,
    samples_per_pos=6,
    samples_per_neg=6,
    whole_samples_per_photo=2,
    pos_weight=3.0,
    sdm_weight=0.15,
    clipseg_prompt="rock crack and fracture line",
    use_vlm=True,
    use_gt_clutter=False,
)

# Exact training order per fold (swin_base_whole_vlm MUST run before tier7 & tier8)
TRAIN_VARIANTS_FULL = (
    "swin_base_whole_vlm",      # Stage II-A whole branch (shared prerequisite for Tier 7 & Tier 8)
    "hetero_cascade_vlm",       # Tier 8: Proposed Dual-FiLM Heterogeneous Cascade
    "cnxv2_local_vlm_tier7",    # Tier 7 base: ConvNeXt-V2 + 1st-order VLM FiLM only (no 2nd-order P_global FiLM)
    "upernet_swin_base",        # Strongest pure-RGB Transformer competitor
    "sam2_ft",                  # Strongest fine-tuned foundation model competitor
)

W_GRID = (0.0, 0.15, 0.25, 0.35, 0.45)
THR_GRID = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)



def read_manifests(folder: Path, *, metadata_only: bool = False) -> list[dict]:
    """Pool manifests before splitting. Resolve relative file references against each CSV."""
    sources = [folder / "manifest.csv"]
    parts = [folder / f"manifest_{sp}.csv" for sp in ("train", "val", "test")]
    if not sources[0].is_file():
        sources = parts
    elif any(p.exists() for p in parts):
        raise ValueError("Provide manifest.csv OR the three part manifests in this directory.")
    records = []
    ids, image_paths = set(), set()
    for path in sources:
        with path.open(encoding="utf-8-sig", newline="") as f:
            required = {"sample_id", "source_project", "confirmed_empty"}
            if not metadata_only:
                required.update(("image_path", "mask_path", "prior_path"))
            rows = csv.DictReader(f)
            missing = required.difference(rows.fieldnames or ())
            if missing:
                raise ValueError(f"{path.name} missing columns {sorted(missing)}")
            for row in rows:
                sid = row["sample_id"].strip()
                if not re.fullmatch(r"[\w-][\w.-]*", sid) or sid.endswith("."):
                    raise ValueError(f"Use a filename-safe sample_id: {sid!r}")
                if sid.casefold() in ids:
                    raise ValueError(f"Duplicate sample_id: {sid}")
                ids.add(sid.casefold())
                if row["confirmed_empty"].strip() not in ("0", "1"):
                    raise ValueError(f"confirmed_empty must be 0 or 1 for {sid}")
                ph = dict(source_id=sid, source_project=row["source_project"].strip(),
                          confirmed_empty=int(row["confirmed_empty"]), multiclass_mask_path="")
                for key in ("image_path", "mask_path", "prior_path"):
                    value = (row.get(key) or "").strip()
                    if value:
                        resolved = (path.parent / value).resolve()
                        ph[key] = str(resolved)
                        if key == "image_path":
                            if resolved in image_paths:
                                raise ValueError(f"Repeated image path for {sid}")
                            image_paths.add(resolved)
                    if not metadata_only and (not value or not Path(ph[key]).is_file()):
                        raise FileNotFoundError(f"{sid}: missing {key}")
                if not metadata_only:
                    with Image.open(ph["image_path"]) as im, Image.open(ph["mask_path"]) as mask:
                        ph["orig_w"], ph["orig_h"] = im.size
                        if im.size != mask.size:
                            raise ValueError(f"Image and mask dimensions disagree for {sid}")
                    with np.load(ph["prior_path"], allow_pickle=False) as data:
                        a = data["priors"]
                        if a.ndim != 3 or a.shape[0] != 5 or not np.isfinite(a).all():
                            raise ValueError(f"Expected five finite prior planes for {sid}")
                records.append(ph)
    if len(records) < 5:
        raise ValueError("At least five independent samples are required.")
    return sorted(records, key=lambda x: x["source_id"])


def make_splits(photos: list[dict], seed: int = 42) -> dict:
    """Round-robin stratification by project and emptiness, then inner validation."""
    n_folds = 5
    photos = sorted(photos, key=lambda x: x["source_id"])
    rng = random.Random(seed)
    # Stratify by (source_project, confirmed_empty) for balanced domain & empty-mask representation
    strata: dict[tuple[str, int], list[str]] = {}
    for ph in photos:
        key = (ph["source_project"], ph["confirmed_empty"])
        strata.setdefault(key, []).append(ph["source_id"])

    fold_test: list[list[str]] = [[] for _ in range(n_folds)]
    # Sort strata by key and round-robin assign after deterministic shuffle
    cursor = 0
    for key in sorted(strata.keys()):
        ids = list(strata[key])
        rng.shuffle(ids)
        for sid in ids:
            fold_test[cursor % n_folds].append(sid)
            cursor += 1

    by_id = {ph["source_id"]: ph for ph in photos}
    folds_spec: list[dict] = []
    for k in range(n_folds):
        te_ids = sorted(fold_test[k])
        te_set = set(te_ids)
        rem_ids = [ph["source_id"] for ph in photos if ph["source_id"] not in te_set]
        # Stratified inner validation split: 20% in eligible positive strata
        rem_strata: dict[tuple[str, int], list[str]] = {}
        for sid in rem_ids:
            ph = by_id[sid]
            rem_strata.setdefault((ph["source_project"], ph["confirmed_empty"]), []).append(sid)
        rng_k = random.Random(seed * 100 + k)
        va_ids: list[str] = []
        tr_ids: list[str] = []
        for skey in sorted(rem_strata.keys()):
            sids = list(rem_strata[skey])
            rng_k.shuffle(sids)
            # Keep empty masks in train so val always evaluates positive cracks cleanly
            if skey[1] == 1:
                tr_ids.extend(sids)
                continue
            n_val = max(1, round(len(sids) * 0.20)) if len(sids) >= 4 else 0
            va_ids.extend(sids[:n_val])
            tr_ids.extend(sids[n_val:])
        va_ids.sort()
        tr_ids.sort()


        assert not (set(te_ids) & set(va_ids)) and not (set(te_ids) & set(tr_ids)) and not (set(va_ids) & set(tr_ids))
        folds_spec.append({
            "fold": k,
            "train_ids": tr_ids,
            "val_ids": va_ids,
            "test_ids": te_ids,
            "n_train": len(tr_ids),
            "n_val": len(va_ids),
            "n_test": len(te_ids),
        })

    # Each independent face contributes once to the outer test sets.
    all_oof = [sid for f in folds_spec for sid in f["test_ids"]]
    assert len(all_oof) == len(photos) and len(set(all_oof)) == len(photos)

    payload = {
        "seed": seed,
        "n_folds": n_folds,
        "total_images": len(photos),
        "folds": folds_spec,
    }
    return payload



def verify_splits(splits: dict) -> None:
    folds = splits["folds"]
    if len(folds) != 5 or [f["fold"] for f in folds] != list(range(5)):
        raise ValueError("Expected five ordered outer folds.")
    covered = [sid for spec in folds for sid in spec["test_ids"]]
    if len(set(covered)) != len(covered) or len(covered) != splits["total_images"]:
        raise ValueError("Invalid out-of-fold coverage.")
    for f in folds:
        ids = f["train_ids"] + f["val_ids"] + f["test_ids"]
        if sorted(ids) != sorted(covered) or not f["test_ids"] or not f["train_ids"]:
            raise ValueError(f"Invalid partition for fold {f['fold']}")
        if not f["val_ids"]:
            raise ValueError("Inner validation is empty. Each fold needs a non-empty-mask "
                             "stratum with at least four samples outside the test set.")


def save_or_check_splits(photos: list[dict], seed: int) -> dict:
    spec = make_splits(photos, seed)
    verify_splits(spec)
    fp = CV_OUT_ROOT / "splits_5fold.json"
    if fp.exists():
        if json.loads(fp.read_text(encoding="utf-8")) != spec:
            raise ValueError("Saved splits differ. Use a new output directory.")
    else:
        fp.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec


def eval_geology_for_probs(local_u8, photos, threshold, *, wg=0.0, stage1_probs=None):
    """Evaluate skeleton geometry at mask resolution using one shared predicted rock mask."""
    by_photo = {}
    for ph in photos:
        sid = ph["source_id"]
        gt = rcb.read_photo_mask(ph) > 0
        hw = (gt.shape[1], gt.shape[0])
        def native(prob):
            p = prob.astype(np.float32) / 255.0
            return p if p.shape == gt.shape else cv2.resize(p, hw, interpolation=cv2.INTER_LINEAR)
        probability = native(local_u8[sid])
        if wg:
            probability = (1.0 - wg) * probability + wg * native(stage1_probs[sid])
        prior = rcb.read_photo_priors(ph, max_long=512)
        rock = cv2.resize(prior[4].astype(np.float32), hw, interpolation=cv2.INTER_LINEAR) >= .5
        by_photo[sid] = eval_geology_from_masks(probability >= threshold, gt, rock_mask=rock)
    errors = [g["e_geo"] for g in by_photo.values() if g["e_geo"] is not None]
    return {
        "n_with_geo": len(errors),
        "e_geo_median": float(np.median(errors)) if errors else None,
        "e_geo_mean": float(np.mean(errors)) if errors else None,
    }, by_photo


def build_cv_model(variant: str, cfg: dict) -> torch.nn.Module:
    if variant == "cnxv2_local_vlm_tier7":
        m = ConvNeXtLocalFiLMNet(
            "convnext_film_tile",
            None,
            use_clahe=True,
            stochastic_depth_prob=0.25,
            use_aspp=True,
            backbone=smod.CNXV2_BACKBONE,
        )
        m.use_prior = True
        m.is_whole = False
        m.use_global_cond = False
        return m
    return smod.build_cacie_model(
        variant,
        sam2_checkpoint=SAM2_CHECKPOINT,
        img_size=cfg["crop_size"],
        whole_size=cfg["whole_size"],
        drop_path=0.25,
        clipseg_prompt=cfg["clipseg_prompt"],
    )


def _save_prob_dir(pdict: dict[str, np.ndarray], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid, arr in pdict.items():
        Image.fromarray(arr).save(out_dir / f"{sid}.png")


def _load_prob_u8(pdir: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for p in sorted(pdir.glob("*.png")):
        out[p.stem] = np.array(Image.open(p).convert("L"), copy=True)
    return out


def _load_prob_f32(pdir: Path) -> dict[str, np.ndarray]:
    """Load saved uint8 probability PNGs as float32 in [0.0, 1.0] (matching rcb.load_stage1_probs)."""
    out: dict[str, np.ndarray] = {}
    for p in sorted(pdir.glob("*.png")):
        out[p.stem] = np.array(Image.open(p).convert("L"), copy=True).astype(np.float32) / 255.0
    return out


def _f32_to_u8_dict(pdict: dict[str, np.ndarray] | None) -> dict[str, np.ndarray] | None:
    if pdict is None:
        return None
    out: dict[str, np.ndarray] = {}
    for sid, arr in pdict.items():
        if arr.dtype == np.uint8:
            out[sid] = arr
        else:
            out[sid] = np.clip(np.round(arr.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    return out


def _fuse_u8_dict(loc_u8: dict[str, np.ndarray], s1_u8: dict[str, np.ndarray], wg: float) -> dict[str, np.ndarray]:
    if wg <= 0.0:
        return loc_u8
    fused: dict[str, np.ndarray] = {}
    for sid, l_arr in loc_u8.items():
        if sid not in s1_u8:
            raise ValueError(f"Missing global probability map for {sid}")
        h, w = l_arr.shape
        g_arr = s1_u8[sid]
        if g_arr.shape != (h, w):
            g_arr = cv2.resize(g_arr, (w, h), interpolation=cv2.INTER_LINEAR)
        p = (1.0 - wg) * (l_arr.astype(np.float32) / 255.0) + wg * (g_arr.astype(np.float32) / 255.0)
        fused[sid] = np.clip(np.round(p * 255.0), 0, 255).astype(np.uint8)
    return fused


def train_and_eval_fold_model(
    fold_k: int,
    variant: str,
    tr_photos: list[dict],
    va_photos: list[dict],
    te_photos: list[dict],
    *,
    seed: int = 42,
    stage1_probs_tr: dict[str, np.ndarray] | None = None,
    stage1_probs_va: dict[str, np.ndarray] | None = None,
    stage1_probs_te: dict[str, np.ndarray] | None = None,
    force: bool = False,
) -> dict:
    run_dir = CV_OUT_ROOT / f"fold{fold_k}" / variant
    res_json = run_dir / "fold_summary.json"
    if (not force) and res_json.is_file() and (run_dir / "test_probs_u8").is_dir():
        return json.loads(res_json.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    for _sp_name, _sp_dict in (("tr", stage1_probs_tr), ("va", stage1_probs_va), ("te", stage1_probs_te)):
        if _sp_dict:
            _sample_arr = next(iter(_sp_dict.values()))
            assert _sample_arr.dtype != np.uint8 and float(_sample_arr.max()) <= 1.001, (
                f"stage1_probs_{_sp_name} must be float32 in [0, 1], got dtype={_sample_arr.dtype}, max={_sample_arr.max()}"
            )
    cfg = TUNNEL_CFG
    fold_seed = int(seed + fold_k * 1000)
    seed_all(fold_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_cv_model(variant, cfg).to(device)
    tot_m, trn_m = smod.count_params_m(model)

    is_whole = bool(getattr(model, "is_whole", False))
    use_global_cond = bool(getattr(model, "use_global_cond", False))
    if is_whole:
        train_ds = rcb.CompactWholeDataset(
            tr_photos,
            samples_per_photo=cfg["whole_samples_per_photo"],
            whole_size=cfg["whole_size"],
            prior_dropout_p=0.20,
            seed=fold_seed,
        )
        bs = 2
        grad_accum = 2
        base_lr = 2.0e-4
        epochs = int(cfg["whole_epochs"])
    else:
        train_ds = rcb.GenericLocalCrackDataset(
            tr_photos,
            crop_size=cfg["crop_size"],
            canon_max_long=cfg["canon_max_long"],
            samples_per_pos=cfg["samples_per_pos"],
            samples_per_neg=cfg["samples_per_neg"],
            global_probs=stage1_probs_tr if use_global_cond else None,
            prior_dropout_p=0.20 if getattr(model, "use_prior", False) else 0.0,
            global_dropout_p=0.30,
            seed=fold_seed,
        )
        bs = int(cfg["batch_size"])
        grad_accum = int(cfg["grad_accum"])
        base_lr = 1.5e-4 if variant == "upernet_swin_base" else 2.5e-4
        epochs = int(cfg["epochs"])

    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=False)
    groups, grp_msg = build_llrd_param_groups(model, base_lr=base_lr, weight_decay=0.01, encoder_lr_mult=0.25, llrd=0.80)
    optimizer = torch.optim.AdamW(groups)
    criterion = FastDualScaleLoss(
        loss="wbce_iou_dice_sdm",
        pos_weight=cfg["pos_weight"],
        boundary_weight=cfg["sdm_weight"],
    )
    ema = ModelEMA(model, decay=0.992)

    warmup = 3
    best_val_score = -1.0
    best_epoch = 0
    best_ckpt = run_dir / "best.pt"
    t_start = time.perf_counter()

    print(
        f"\n[CV Fold {fold_k}] TRAIN {variant} | seed={fold_seed} | params={tot_m:.2f}M (train={trn_m:.2f}M) "
        f"| tr={len(tr_photos)} va={len(va_photos)} te={len(te_photos)} | steps/ep={len(loader)} | {grp_msg}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        train_ds.set_epoch(ep)
        if ep <= warmup:
            lr_scale = ep / warmup
        else:
            prog = (ep - warmup) / max(1, epochs - warmup)
            lr_scale = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g, base_g in zip(optimizer.param_groups, groups):
            g["lr"] = base_g["lr"] * lr_scale

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for step, batch in enumerate(loader, 1):
            rgb = batch["rgb"].to(device, non_blocking=True)
            clahe = batch["clahe"].to(device, non_blocking=True)
            pri = batch["prior"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            phi = batch["phi"].to(device, non_blocking=True)
            pg = batch["p_global"].to(device, non_blocking=True) if "p_global" in batch else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(rgb, pri, clahe, pg, return_aux=True)
                logits, aux_list = out if isinstance(out, tuple) else (out, ())
            loss = criterion(logits.float(), mask, valid, phi)
            if aux_list:
                loss = loss + 0.25 * sum(criterion(a.float(), mask, valid, phi) for a in aux_list) / len(aux_list)

            (loss / grad_accum).backward()
            loss_sum += float(loss.detach().cpu())
            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

        if ep % 5 == 0 or ep >= epochs - 1:
            val_u8 = rcb.predict_split_compact(
                ema.ema, va_photos, device,
                canon_max_long=cfg["canon_max_long"], whole_size=cfg["whole_size"],
                crop_size=cfg["crop_size"], stride=cfg["stride"], tta_mode="none",
                global_probs=stage1_probs_va if use_global_cond else None,
            )
            val_s, _ = rcb.eval_compact_probs_native(val_u8, va_photos, threshold=0.50, compute_sweep=False, compute_cl=False)
            cur = val_s["macro_miou"]
            mark = ""
            if cur > best_val_score:
                best_val_score = cur
                best_epoch = ep
                torch.save({"model_state": ema.ema.state_dict(), "epoch": ep, "val_summary": val_s}, best_ckpt)
                mark = " *BEST*"
            print(
                f"  ep {ep:02d}/{epochs} | loss={loss_sum/max(1,len(loader)):.4f} "
                f"| inner-val mIoU={cur*100:.2f}% | posFgIoU={val_s['pos_macro_fg_iou']:.4f}{mark}",
                flush=True,
            )

    train_sec = time.perf_counter() - t_start
    del train_ds, loader, optimizer, ema
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Full D4 8x TTA inference on inner-val & strictly locked fold test set
    va_u8 = rcb.predict_split_compact(
        model, va_photos, device,
        canon_max_long=cfg["canon_max_long"], whole_size=cfg["whole_size"],
        crop_size=cfg["crop_size"], stride=cfg["stride"], tta_mode="d4",
        global_probs=stage1_probs_va if use_global_cond else None,
    )
    te_u8 = rcb.predict_split_compact(
        model, te_photos, device,
        canon_max_long=cfg["canon_max_long"], whole_size=cfg["whole_size"],
        crop_size=cfg["crop_size"], stride=cfg["stride"], tta_mode="d4",
        global_probs=stage1_probs_te if use_global_cond else None,
    )

    # Save raw uint8 probability maps for subsequent post-fusion and geometry evaluation.
    _save_prob_dir(va_u8, run_dir / "val_probs_u8")
    _save_prob_dir(te_u8, run_dir / "test_probs_u8")

    # If Stage II-A whole model, also cache train D4 probabilities for Stage II-B cascade
    if is_whole:
        tr_u8 = rcb.predict_split_compact(
            model, tr_photos, device,
            canon_max_long=cfg["canon_max_long"], whole_size=cfg["whole_size"],
            crop_size=cfg["crop_size"], stride=cfg["stride"], tta_mode="d4",
        )
        _save_prob_dir(tr_u8, run_dir / "stage1_probs/train")
        _save_prob_dir(va_u8, run_dir / "stage1_probs/val")
        _save_prob_dir(te_u8, run_dir / "stage1_probs/test")

    # Calibrate threshold & w_g strictly on inner-val
    use_fusion = bool(use_global_cond and stage1_probs_va is not None and stage1_probs_te is not None)
    w_grid = W_GRID if use_fusion else (0.0,)
    best_thr, best_wg, best_cal = 0.50, 0.0, -1.0
    for wg in w_grid:
        for thr in THR_GRID:
            s_tmp, _ = rcb.eval_compact_probs_native(
                va_u8, va_photos, threshold=thr, wg=wg, stage1_probs=stage1_probs_va,
                compute_sweep=False, compute_cl=False,
            )
            if s_tmp["macro_miou"] > best_cal:
                best_cal, best_wg, best_thr = s_tmp["macro_miou"], wg, thr

    val_cal_s, val_cal_rows = rcb.eval_compact_probs_native(
        va_u8, va_photos, threshold=best_thr, wg=best_wg, stage1_probs=stage1_probs_va,
        compute_sweep=True, compute_cl=True,
    )
    test_cal_s, test_cal_rows = rcb.eval_compact_probs_native(
        te_u8, te_photos, threshold=best_thr, wg=best_wg, stage1_probs=stage1_probs_te,
        compute_sweep=True, compute_cl=True,
    )
    # Also evaluate zero-tuning default t=0.50 (w_g=0.15 for cascade, 0.0 otherwise)
    def_wg = 0.15 if use_fusion else 0.0
    test_raw50_s, test_raw50_rows = rcb.eval_compact_probs_native(
        te_u8, te_photos, threshold=0.50, wg=def_wg, stage1_probs=stage1_probs_te,
        compute_sweep=True, compute_cl=True,
    )
    stage1_te_u8 = _f32_to_u8_dict(stage1_probs_te)
    geo_agg, geo_per_photo = eval_geology_for_probs(
        te_u8, te_photos, best_thr, wg=best_wg, stage1_probs=stage1_te_u8,
    )
    for row in test_cal_rows:
        row["fold"] = fold_k
        row["locked_thr"] = best_thr
        row["locked_wg"] = best_wg
        row["geology"] = geo_per_photo.get(row["source_id"], {})
    for row in test_raw50_rows:
        row["fold"] = fold_k

    # Save fused uint8 probs for downstream instant lookup
    if use_fusion and best_wg > 0.0 and stage1_te_u8 is not None:
        _save_prob_dir(_fuse_u8_dict(te_u8, stage1_te_u8, best_wg), run_dir / "test_probs_fused_u8")

    (run_dir / "per_photo_test_cal.json").write_text(json.dumps(test_cal_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "per_photo_test_raw50.json").write_text(json.dumps(test_raw50_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "fold": fold_k,
        "variant": variant,
        "seed": fold_seed,
        "params_total_m": round(tot_m, 2),
        "params_train_m": round(trn_m, 2),
        "best_epoch": int(best_epoch),
        "train_seconds": round(train_sec, 1),
        "locked_thr": best_thr,
        "locked_wg": best_wg,
        "val_cal": val_cal_s,
        "test_cal": test_cal_s,
        "test_raw50": test_raw50_s,
        "test_geology": geo_agg,
    }
    res_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[CV Fold {fold_k}] DONE {variant} ({train_sec/60:.1f}m) | "
        f"val={val_cal_s['macro_miou']*100:.2f}% -> TEST={test_cal_s['macro_miou']*100:.2f}% "
        f"(raw50={test_raw50_s['macro_miou']*100:.2f}%) | CL1.0={test_cal_s['macro_cl_1_0']*100:.2f}% "
        f"| nrFP per mille={test_cal_s['nonrock_fp_permille']} | medEgeo={geo_agg.get('e_geo_median')}",
        flush=True,
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def evaluate_tier7_postfusion_fold(
    fold_k: int,
    va_photos: list[dict],
    te_photos: list[dict],
    *,
    force: bool = False,
) -> dict | None:
    """Evaluate EXACT Tier 7 (cnxv2_local_vlm_tier7 + swin_base_whole_vlm probability post-fusion, NO 2nd-order FiLM)."""
    loc_dir = CV_OUT_ROOT / f"fold{fold_k}" / "cnxv2_local_vlm_tier7"
    s1_dir = CV_OUT_ROOT / f"fold{fold_k}" / "swin_base_whole_vlm"
    if not ((loc_dir / "test_probs_u8").is_dir() and (s1_dir / "stage1_probs/test").is_dir()):
        return None

    out_dir = CV_OUT_ROOT / f"fold{fold_k}" / "prob_postfusion_tier7"
    res_json = out_dir / "fold_summary.json"
    if (not force) and res_json.is_file():
        return json.loads(res_json.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    va_u8 = _load_prob_u8(loc_dir / "val_probs_u8")
    te_u8 = _load_prob_u8(loc_dir / "test_probs_u8")
    s1_va_f32 = _load_prob_f32(s1_dir / "stage1_probs/val")
    s1_te_f32 = _load_prob_f32(s1_dir / "stage1_probs/test")
    s1_te_u8 = _load_prob_u8(s1_dir / "stage1_probs/test")

    # Identical val-only calibration grid to Tier 8
    best_thr, best_wg, best_cal = 0.50, 0.15, -1.0
    for wg in W_GRID:
        for thr in THR_GRID:
            s_tmp, _ = rcb.eval_compact_probs_native(
                va_u8, va_photos, threshold=thr, wg=wg, stage1_probs=s1_va_f32,
                compute_sweep=False, compute_cl=False,
            )
            if s_tmp["macro_miou"] > best_cal:
                best_cal, best_wg, best_thr = s_tmp["macro_miou"], wg, thr

    val_cal_s, _ = rcb.eval_compact_probs_native(
        va_u8, va_photos, threshold=best_thr, wg=best_wg, stage1_probs=s1_va_f32,
        compute_sweep=True, compute_cl=True,
    )
    test_cal_s, test_cal_rows = rcb.eval_compact_probs_native(
        te_u8, te_photos, threshold=best_thr, wg=best_wg, stage1_probs=s1_te_f32,
        compute_sweep=True, compute_cl=True,
    )
    test_raw50_s, test_raw50_rows = rcb.eval_compact_probs_native(
        te_u8, te_photos, threshold=0.50, wg=0.15, stage1_probs=s1_te_f32,
        compute_sweep=True, compute_cl=True,
    )
    geo_agg, geo_per_photo = eval_geology_for_probs(
        te_u8, te_photos, best_thr, wg=best_wg, stage1_probs=s1_te_u8,
    )
    for row in test_cal_rows:
        row["fold"] = fold_k
        row["locked_thr"] = best_thr
        row["locked_wg"] = best_wg
        row["geology"] = geo_per_photo.get(row["source_id"], {})
    for row in test_raw50_rows:
        row["fold"] = fold_k

    _save_prob_dir(_fuse_u8_dict(te_u8, s1_te_u8, best_wg), out_dir / "test_probs_fused_u8")
    (out_dir / "per_photo_test_cal.json").write_text(json.dumps(test_cal_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "per_photo_test_raw50.json").write_text(json.dumps(test_raw50_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "fold": fold_k,
        "variant": "prob_postfusion_tier7",
        "params_total_m": 127.94,
        "params_train_m": 127.94,
        "locked_thr": best_thr,
        "locked_wg": best_wg,
        "val_cal": val_cal_s,
        "test_cal": test_cal_s,
        "test_raw50": test_raw50_s,
        "test_geology": geo_agg,
    }
    res_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[CV Fold {fold_k}] DONE prob_postfusion_tier7 (wg={best_wg}, thr={best_thr}) | "
        f"val={val_cal_s['macro_miou']*100:.2f}% -> TEST={test_cal_s['macro_miou']*100:.2f}% "
        f"| CL1.0={test_cal_s['macro_cl_1_0']*100:.2f}% | nrFP per mille={test_cal_s['nonrock_fp_permille']}",
        flush=True,
    )
    return summary



def _load_oof_rows(path: Path, spec: dict) -> dict[str, dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    keyed = {row["source_id"]: row for row in rows}
    if (len(keyed) != len(rows) or set(keyed) != set(spec["test_ids"])
            or any(row["fold"] != spec["fold"] for row in rows)):
        raise ValueError(f"Duplicate IDs, missing rows or incorrect fold assignments in {path}")
    return keyed


def aggregate_5fold_oof(splits: dict) -> dict:
    """Pool only complete models. Keep calibrated and fixed-threshold rows separate."""
    verify_splits(splits)
    eval_models = ["hetero_cascade_vlm", "prob_postfusion_tier7", "swin_base_whole_vlm",
                   "cnxv2_local_vlm_tier7", "upernet_swin_base", "sam2_ft"]
    pooled_cal = {}
    pooled_raw50 = {}
    fold_summaries = {}
    incomplete = {}
    for model in eval_models:
        cal, raw, summaries = {}, {}, []
        for spec in splits["folds"]:
            k = spec["fold"]
            folder = CV_OUT_ROOT / f"fold{k}" / model
            if not (folder / "fold_summary.json").is_file():
                continue
            summary = json.loads((folder / "fold_summary.json").read_text(encoding="utf-8"))
            if summary["fold"] != k or summary["variant"] != model:
                raise ValueError(f"Wrong fold or model in {folder}")
            summaries.append(summary)
            cal.update(_load_oof_rows(folder / "per_photo_test_cal.json", spec))
            raw.update(_load_oof_rows(folder / "per_photo_test_raw50.json", spec))
        if len(summaries) == 5:
            pooled_cal[model], pooled_raw50[model] = cal, raw
            fold_summaries[model] = summaries
        elif summaries:
            incomplete[model] = [f["fold"] for f in summaries]

    def _agg_model(row_map: dict[str, dict], f_list: list[dict], key: str = "test_cal") -> dict:
        rows = [row_map[k] for k in sorted(row_map)]
        pos_rows = [r for r in rows if r["has_gt_crack"] == 1]
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        tn = sum(r["tn"] for r in rows)
        fg_micro = tp / max(1, tp + fp + fn)
        bg_micro = tn / max(1, tn + fp + fn)
        micro_miou = 0.5 * (fg_micro + bg_micro)
        cl_vals = [r["cl_1_0"] for r in rows if r.get("cl_1_0") is not None]
        nr_vals = [r["nonrock_fp_permille"] for r in rows if r.get("nonrock_fp_permille") is not None]
        egeo_vals = [r["geology"]["e_geo"] for r in pos_rows if r.get("geology", {}).get("e_geo") is not None]
        fold_mious = [fs[key]["macro_miou"] * 100.0 for fs in f_list]
        return {
            "n_oof_images": len(rows),
            "n_pos_images": len(pos_rows),
            "n_folds_done": len(f_list),
            "oof_macro_miou_pct": round(float(np.mean([r["miou"] for r in rows])) * 100.0, 2),
            "oof_pos_macro_miou_pct": round(float(np.mean([r["miou"] for r in pos_rows])) * 100.0, 2),
            "oof_micro_miou_pct": round(float(micro_miou) * 100.0, 2),
            "oof_macro_fg_iou": round(float(np.mean([r["fg_iou"] for r in rows])), 4),
            "oof_pos_fg_iou": round(float(np.mean([r["fg_iou"] for r in pos_rows])), 4),
            "oof_pos_dice": round(float(np.mean([r["f1"] for r in pos_rows])), 4),
            "oof_macro_cl10_pct": round(float(np.mean(cl_vals)) * 100.0, 2) if cl_vals else None,
            "oof_nonrock_fp_mean_permille": round(float(np.mean(nr_vals)), 4) if nr_vals else None,
            "oof_nonrock_fp_median_permille": round(float(np.median(nr_vals)), 4) if nr_vals else None,
            "oof_egeo_median": round(float(np.median(egeo_vals)), 4) if egeo_vals else None,
            "oof_egeo_mean": round(float(np.mean(egeo_vals)), 4) if egeo_vals else None,
            "fold_miou_mean_pct": round(float(np.mean(fold_mious)), 2) if fold_mious else None,
            "fold_miou_std_pct": round(float(np.std(fold_mious, ddof=1)), 2) if len(fold_mious) > 1 else 0.0,
        }

    leaderboard = {}
    leaderboard_raw50 = {}
    for m in pooled_cal:
        leaderboard[m] = _agg_model(pooled_cal[m], fold_summaries[m])
        leaderboard_raw50[m] = _agg_model(pooled_raw50[m], fold_summaries[m], "test_raw50")

    # 10,000-iteration paired permutation significance tests (Proposed Tier 8 vs every competitor)
    paired_tests: dict[str, dict] = {}
    if "hetero_cascade_vlm" in pooled_cal:
        prop_cal = pooled_cal["hetero_cascade_vlm"]
        prop_raw = pooled_raw50["hetero_cascade_vlm"]
        for comp in eval_models:
            if comp == "hetero_cascade_vlm" or comp not in pooled_cal:
                continue
            common_all = sorted(set(prop_cal) & set(pooled_cal[comp]))
            common_pos = [k for k in common_all if prop_cal[k]["has_gt_crack"] == 1]
            if not common_all or not common_pos:
                continue
            comp_res: dict[str, dict] = {}
            # 1. All OOF images calibrated mIoU (in percentage points)
            a_m = np.array([prop_cal[k]["miou"] * 100.0 for k in common_all])
            b_m = np.array([pooled_cal[comp][k]["miou"] * 100.0 for k in common_all])
            comp_res["all_cal_miou_pp"] = paired_bootstrap_and_perm(a_m, b_m, n_boot=10000, seed=42)
            # 2. Positive-crack OOF images calibrated mIoU & FgIoU
            a_pm = np.array([prop_cal[k]["miou"] * 100.0 for k in common_pos])
            b_pm = np.array([pooled_cal[comp][k]["miou"] * 100.0 for k in common_pos])
            comp_res["pos_cal_miou_pp"] = paired_bootstrap_and_perm(a_pm, b_pm, n_boot=10000, seed=42)
            a_pf = np.array([prop_cal[k]["fg_iou"] * 100.0 for k in common_pos])
            b_pf = np.array([pooled_cal[comp][k]["fg_iou"] * 100.0 for k in common_pos])
            comp_res["pos_cal_fgiou_pp"] = paired_bootstrap_and_perm(a_pf, b_pf, n_boot=10000, seed=42)
            # 3. Zero-tuning default t=0.50 mIoU
            a_r50 = np.array([prop_raw[k]["miou"] * 100.0 for k in common_all])
            b_r50 = np.array([pooled_raw50[comp][k]["miou"] * 100.0 for k in common_all])
            comp_res["all_raw50_miou_pp"] = paired_bootstrap_and_perm(a_r50, b_r50, n_boot=10000, seed=42)
            # 4. CL_1.0 on positive images
            cl_keys = [k for k in common_pos if prop_cal[k].get("cl_1_0") is not None and pooled_cal[comp][k].get("cl_1_0") is not None]
            if cl_keys:
                a_cl = np.array([prop_cal[k]["cl_1_0"] * 100.0 for k in cl_keys])
                b_cl = np.array([pooled_cal[comp][k]["cl_1_0"] * 100.0 for k in cl_keys])
                comp_res["pos_cl10_pp"] = paired_bootstrap_and_perm(a_cl, b_cl, n_boot=10000, seed=42)
            # 5. Non-rock FP density (negative mean_diff = Proposed has LOWER FP!)
            nr_keys = [k for k in common_all if prop_cal[k].get("nonrock_fp_permille") is not None and pooled_cal[comp][k].get("nonrock_fp_permille") is not None]
            if nr_keys:
                a_nr = np.array([prop_cal[k]["nonrock_fp_permille"] for k in nr_keys])
                b_nr = np.array([pooled_cal[comp][k]["nonrock_fp_permille"] for k in nr_keys])
                comp_res["all_nonrock_fp_permille"] = paired_bootstrap_and_perm(a_nr, b_nr, n_boot=10000, seed=42)
            # 6. Geology E_geo (negative mean_diff = Proposed has LOWER error!)
            eg_keys = [
                k for k in common_pos
                if prop_cal[k].get("geology", {}).get("e_geo") is not None
                and pooled_cal[comp][k].get("geology", {}).get("e_geo") is not None
            ]
            if eg_keys:
                a_eg = np.array([prop_cal[k]["geology"]["e_geo"] for k in eg_keys])
                b_eg = np.array([pooled_cal[comp][k]["geology"]["e_geo"] for k in eg_keys])
                comp_res["pos_egeo"] = paired_bootstrap_and_perm(a_eg, b_eg, n_boot=10000, seed=42)
            paired_tests[f"hetero_cascade_vlm_vs_{comp}"] = comp_res

    final_payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "leaderboard_val_calibrated": leaderboard,
        "leaderboard_raw_t50": leaderboard_raw50,
        "paired_permutation_10k": paired_tests,
        "incomplete_folds_by_model": incomplete,
    }
    (CV_OUT_ROOT / "cv5_final_summary.json").write_text(
        json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write clean CSV leaderboard
    if leaderboard:
        cols = ["model"] + list(next(iter(leaderboard.values())).keys())
        with (CV_OUT_ROOT / "cv5_leaderboard.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for m, stats in leaderboard.items():
                w.writerow({"model": m, **stats})

    print("Complete models, pooled out-of-fold macro and micro mIoU (%)")
    for name, summary in leaderboard.items():
        print(name, summary["oof_macro_miou_pct"], summary["oof_micro_miou_pct"])
    if incomplete:
        print("Excluded incomplete models. Available folds:", incomplete)
    if not leaderboard:
        print("No model has predictions from all five folds yet.")
    return final_payload


def run_queue(photos, splits, *, preset, folds, force):
    by_id = {p["source_id"]: p for p in photos}
    variants = TRAIN_VARIANTS_FULL if preset == "full" else TRAIN_VARIANTS_FULL[:2]
    for k in folds:
        spec = splits["folds"][k]
        tr, va, te = ([by_id[sid] for sid in spec[f"{role}_ids"]]
                      for role in ("train", "val", "test"))
        for variant in variants:
            opts = {}
            if variant == "hetero_cascade_vlm":
                base = CV_OUT_ROOT / f"fold{k}" / "swin_base_whole_vlm" / "stage1_probs"
                for part, ids, name in [("train", tr, "tr"), ("val", va, "va"), ("test", te, "te")]:
                    probs = _load_prob_f32(base / part)
                    if set(probs) != {p["source_id"] for p in ids}:
                        raise ValueError(f"Incorrect global probability cache for fold {k}, {part}")
                    opts["stage1_probs_" + name] = probs
            train_and_eval_fold_model(k, variant, tr, va, te, seed=splits["seed"], force=force, **opts)
            if variant == "cnxv2_local_vlm_tier7":
                evaluate_tier7_postfusion_fold(k, va, te, force=force)
    return aggregate_5fold_oof(splits)


def main(argv=None):
    global CV_OUT_ROOT, SAM2_CHECKPOINT
    parser = argparse.ArgumentParser(description="Nested five-fold validation on tunnel-face images")
    parser.add_argument("--manifest-dir", type=Path, help="Directory with manifest.csv or the three part CSVs.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/tunnel_cv"))
    parser.add_argument("--preset", choices=("proposed", "full"), default="proposed")
    parser.add_argument("--sam2-checkpoint", type=Path, help="SAM 2 Hiera-L checkpoint for the full preset.")
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Retrain selected folds, including their global model.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split-only", action="store_true", help="Read manifest metadata only and save the partition.")
    mode.add_argument("--aggregate-only", action="store_true", help="Validate and pool existing predictions.")
    args = parser.parse_args(argv)
    CV_OUT_ROOT = args.output_root.resolve()
    if args.aggregate_only:
        spec = json.loads((CV_OUT_ROOT / "splits_5fold.json").read_text(encoding="utf-8"))
        return aggregate_5fold_oof(spec)
    if not args.manifest_dir:
        parser.error("--manifest-dir is required for splitting or training")
    if len(args.folds) != len(set(args.folds)):
        parser.error("Each fold may be requested only once")
    if not 0 <= args.seed < 2**32 - 4000:
        parser.error("Choose a seed between 0 and 4294963295")
    if not args.split_only and args.preset == "full":
        if not args.sam2_checkpoint or not args.sam2_checkpoint.is_file():
            parser.error("--preset full requires --sam2-checkpoint pointing to the checkpoint file")
        SAM2_CHECKPOINT = args.sam2_checkpoint.resolve()
    photos = read_manifests(args.manifest_dir, metadata_only=args.split_only)
    CV_OUT_ROOT.mkdir(exist_ok=True, parents=True)
    spec = save_or_check_splits(photos, args.seed)
    for fold in spec["folds"]:
        print(f"Fold {fold['fold']}  train={fold['n_train']}  val={fold['n_val']}  test={fold['n_test']}")
    if args.split_only:
        return spec

    # Prevent a changed input manifest or a changed comparison set from reusing old results.
    signature = hashlib.sha256(json.dumps(photos, sort_keys=True).encode("utf-8")).hexdigest()
    run_spec = {"manifest_digest": signature, "seed": args.seed, "preset": args.preset,
                "sam2_checkpoint": args.sam2_checkpoint.name if args.sam2_checkpoint else None}
    fp = CV_OUT_ROOT / "run_config.json"
    if fp.exists() and json.loads(fp.read_text(encoding="utf-8")) != run_spec:
        raise ValueError("Existing run configuration differs. Choose a new output directory.")
    fp.write_text(json.dumps(run_spec, indent=2), encoding="utf-8")
    return run_queue(photos, spec, preset=args.preset, folds=args.folds, force=args.force)


if __name__ == "__main__":
    main()
