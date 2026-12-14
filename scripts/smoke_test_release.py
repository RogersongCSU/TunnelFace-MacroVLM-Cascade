"""Zero-Data Automated Release Smoke Test (CPU/GPU).

Verifies all core components promised in the Data & Code Availability Statement without
requiring private tunnel images or large downloaded checkpoints:
  1. All Stage I / II / III and benchmark modules import cleanly.
  2. Stage II decoupled Swin-Base whole-image branch + ConvNeXt-V2 local dual-FiLM branch
     forward pass & empty-tile protected composite loss (wBCE + SoftIoU + Dice + SDM).
  3. Stage III sparse CSR skeleton graph splitting, loop-protected RDP polyline vectorization,
     non-rock dilution correction P21_rock, and EXACT uniform scale invariance (c=0.0025 vs c=4.0,
     max float diff <= 1e-15).
  4. Paired 10,000-iteration permutation significance test & closed-form 3D relief error bounds.
  5. Canonical zero-leakage relative-path split manifests for GeoCrack (49), S2DS (743), DeepCrack (537).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (
    SRC_DIR,
    SRC_DIR / "stage1_macro_prior",
    SRC_DIR / "stage2_hetero_cascade",
    SRC_DIR / "stage3_geology",
    SRC_DIR / "benchmarks",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
from scipy.stats import wasserstein_distance
from skimage.morphology import skeletonize
import torch


def check_stage1_geometry_and_prompts() -> None:
    import p1_geometry
    import p1_prompts
    import p1_engine
    import domain_prior_builder

    assert p1_geometry.cache_size(8000, 6000) == (1024, 768)
    assert p1_geometry.cache_size(640, 480) == (640, 480)
    assert p1_engine.inner_box(800, 600) == (0, 44, 352, 308)

    # Synthetic macro probability fields: central rock face surrounded by arch/rubble/machinery
    h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w]
    rock = np.exp(-(((xx - 80.0) / 38.0) ** 2 + ((yy - 64.0) / 30.0) ** 2)).astype(np.float32)
    arch = (yy < 22).astype(np.float32) * 0.9
    rubble = (yy > 105).astype(np.float32) * 0.9
    mach = ((xx < 20) & (yy > 40)).astype(np.float32) * 0.85
    denom = rock + arch + rubble + mach + 1e-4
    p4 = np.stack([rock, arch, rubble, mach], axis=0) / denom[None]
    margin = np.clip(p4[0] - np.max(p4[1:], axis=0) + 0.5, 0.0, 1.0).astype(np.float32)

    pr_tunnel = p1_prompts.make_prompts(margin, p4[0], p4[1], p4[2], p4[3], (w, h))
    pr_domain = domain_prior_builder._generic_deterministic_prompts(margin, p4, (w, h))
    assert len(pr_tunnel["point_coords"]) >= 1
    assert len(pr_domain["point_coords"]) >= 1
    soft = p1_engine._soften(rock > 0.5)
    assert soft.shape == (h, w) and 0.0 <= float(soft.min()) <= float(soft.max()) <= 1.0
    print("[PASS] 1/5 Stage I macro geometry, interior EDT-FPS prompts & Gaussian-CDF softening")


def check_stage2_hetero_cascade() -> None:
    import dualscale_v3
    import sota_models

    torch.manual_seed(42)
    # Instantiate exact proposed Stage II-A (Swin-Base whole) & Stage II-B (ConvNeXt-V2 dual-FiLM local)
    m_whole = sota_models.build_cacie_model("swin_base_whole_vlm", whole_size=256, pretrained=False).eval()
    m_local = sota_models.build_cacie_model("hetero_cascade_vlm", img_size=128, pretrained=False).eval()
    m_crack = sota_models.build_cacie_model("crackformer", pretrained=False).eval()

    with torch.no_grad():
        rgb_w = torch.rand(1, 3, 256, 256)
        pri_w = torch.rand(1, 5, 256, 256)
        cla_w = torch.rand(1, 1, 256, 256)
        out_w, aux_w = m_whole(rgb_w, pri_w, cla_w, return_aux=True)
        assert out_w.shape == (1, 1, 256, 256) and len(aux_w) == 2

        rgb_l = torch.rand(2, 3, 128, 128)
        pri_l = torch.rand(2, 5, 128, 128)
        cla_l = torch.rand(2, 1, 128, 128)
        pgl_l = torch.sigmoid(out_w[:, :, :128, :128]).repeat(2, 1, 1, 1)
        out_l, aux_l = m_local(rgb_l, pri_l, cla_l, pgl_l, return_aux=True)
        assert out_l.shape == (2, 1, 128, 128) and len(aux_l) == 2

        out_cf = m_crack(rgb_l)
        assert out_cf.shape == (2, 1, 128, 128)

    # Verify empty-tile protected composite loss (1 positive tile + 1 empty background tile)
    loss_fn = dualscale_v3.FastDualScaleLoss(loss="wbce_iou_dice_sdm", pos_weight=3.0, boundary_weight=0.15)
    target = torch.zeros(2, 1, 128, 128)
    target[0, 0, 20:100, 64] = 1.0
    valid = torch.ones(2, 1, 128, 128)
    sdm = torch.zeros(2, 1, 128, 128)
    sdm[0, 0] = torch.from_numpy(
        dualscale_v3.fast_signed_distance_map(
            target[0, 0].numpy().astype(np.uint8),
            valid[0, 0].numpy().astype(np.uint8),
        )
    )
    loss = loss_fn(out_l, target, valid, sdm) + 0.2 * sum(loss_fn(a, target, valid, sdm) for a in aux_l)
    assert torch.isfinite(loss) and float(loss) > 0.0
    # Also verify pure all-empty batch never yields NaN/Inf
    empty_loss = loss_fn(out_l, torch.zeros_like(target), valid, torch.zeros_like(sdm))
    assert torch.isfinite(empty_loss) and float(empty_loss) > 0.0
    print(f"[PASS] 2/5 Stage II decoupled Swin-Base -> ConvNeXt-V2 dual-FiLM & empty-tile loss ({float(loss):.4f})")


def check_stage3_vectorization_and_scale_invariance() -> None:
    import skeleton_polylines_v2 as sp
    import stitched_metrics_v2 as sm

    h, w = 256, 256
    gt = np.zeros((h, w), dtype=bool)
    pred = np.zeros((h, w), dtype=bool)
    # Create an intersecting fracture network + closed loop
    gt[40:210, 80] = True
    gt[120, 40:200] = True
    for t in range(40):
        gt[60 + t, 150 + t] = True
    pred[42:208, 81] = True
    pred[121, 42:198] = True
    for t in range(38):
        pred[61 + t, 151 + t] = True

    sk_g = skeletonize(gt)
    sk_p = skeletonize(pred)
    poly_p = sp.skeleton_polylines(sk_p, min_length_px=3.0, epsilon_px=2.0)
    assert poly_p["polyline_count"] >= 3

    g_p = sm.skeleton_geometry(sk_p)
    g_g = sm.skeleton_geometry(sk_g)
    rock = np.zeros((h, w), dtype=bool)
    rock[20:236, 20:236] = True
    gf = sm.geology_fidelity(
        g_p,
        g_g,
        h * w,
        rock_area=int(rock.sum()),
        pred_rock_length_px=sm.skeleton_arc_length_in_region(sk_p, rock),
        truth_rock_length_px=sm.skeleton_arc_length_in_region(sk_g, rock),
    )
    assert gf["e_geo"] is not None and gf["p21_rock_pred"] > gf["p21_pred"]

    # Theorem 1 numerical verification: exact uniform scale invariance across c in {0.0025, 4.0}
    pred_lens = np.array([c["arc_length_px"] for c in g_p["components"] if c["arc_length_px"] > 0], dtype=np.float64)
    gt_lens = np.array([c["arc_length_px"] for c in g_g["components"] if c["arc_length_px"] > 0], dtype=np.float64)
    max_diff = 0.0
    for c in (0.0025, 4.0):
        p21_p_m = (g_p["arc_length_px"] * c) / (h * w * c * c)
        p21_g_m = (g_g["arc_length_px"] * c) / (h * w * c * c)
        e_p21_m = abs(p21_p_m - p21_g_m) / p21_g_m
        e_len_m = float(wasserstein_distance(pred_lens * c, gt_lens * c) / np.mean(gt_lens * c))
        e_ori_m = sm._orientation_error(
            np.asarray(g_p["orientation_histogram"]["arc_lengths_px"]) * c,
            np.asarray(g_g["orientation_histogram"]["arc_lengths_px"]) * c,
        )
        max_diff = max(
            max_diff,
            abs(e_p21_m - gf["e_p21"]),
            abs(e_len_m - gf["e_len"]),
            abs(e_ori_m - gf["e_ori"]),
        )
    assert max_diff <= 1e-15, f"Scale invariance violated: max_diff={max_diff}"
    print(f"[PASS] 3/5 Stage III CSR polylines ({poly_p['polyline_count']} traces) & scale invariance (max diff={max_diff:.2e})")


def check_stats_and_3d_bounds() -> None:
    import eval_paired_stats as eps
    import audit_stage1_sensitivity_and_vram as aud

    rng = np.random.default_rng(0)
    b = rng.uniform(0.50, 0.70, size=50)
    a = b + 0.05 + rng.normal(0.0, 0.01, size=50)
    res = eps.paired_bootstrap_and_perm(a, b, n_boot=2000, seed=42)
    assert res["mean_diff"] > 0.04 and res["perm_p_two_sided"] < 0.01

    bounds = aud.compute_3d_relief_error_bounds()
    assert len(bounds["grid"]) == 16
    print("[PASS] 4/5 Paired permutation test & closed-form 3D relief perspective error bounds")


def check_public_split_manifests() -> None:
    expected = {
        "geocrack_splits.csv": {"train": 31, "val": 8, "test": 10},
        "s2ds_splits.csv": {"train": 563, "val": 87, "test": 93},
        "deepcrack_splits.csv": {"train": 270, "val": 30, "test": 237},
    }
    splits_dir = REPO_ROOT / "splits"
    for fname, exp_counts in expected.items():
        fpath = splits_dir / fname
        assert fpath.is_file(), f"Missing split file: {fpath}"
        counts = {"train": 0, "val": 0, "test": 0}
        seen_split_ids: set[tuple[str, str]] = set()
        seen_relpaths: set[str] = set()
        with fpath.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                sp = row["split"]
                sid = row["sample_id"]
                rel = row["image_relpath"]
                assert sp in counts, f"Unexpected split {sp!r} in {fname}"
                assert (sp, sid) not in seen_split_ids, f"Duplicate (split, sample_id) {(sp, sid)!r} in {fname}"
                assert rel not in seen_relpaths, f"Duplicate image_relpath {rel!r} across splits in {fname}"
                seen_split_ids.add((sp, sid))
                seen_relpaths.add(rel)
                counts[sp] += 1
                for k, v in row.items():
                    if k.endswith("relpath"):
                        assert not Path(v).is_absolute() and ":" not in v and "\\" not in v, (
                            f"Non-relative path in {fname}: {v!r}"
                        )
        assert counts == exp_counts, f"Split count mismatch in {fname}: got {counts}, expected {exp_counts}"
    print("[PASS] 5/5 Canonical zero-leakage public split manifests verified (GeoCrack 49 / S2DS 743 / DeepCrack 537)")


def main() -> None:
    check_stage1_geometry_and_prompts()
    check_stage2_hetero_cascade()
    check_stage3_vectorization_and_scale_invariance()
    check_stats_and_3d_bounds()
    check_public_split_manifests()
    print("\nALL 5 RELEASE SMOKE CHECKS PASSED.")


if __name__ == "__main__":
    main()
