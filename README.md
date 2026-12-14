# TunnelFace-MacroVLM-Cascade

Official PyTorch implementation of:

**Tunnel Face Fracture Segmentation and 2D Geological Quantification Using Macro Vision-Language Priors and a Heterogeneous Cascade Network**  
*(基于宏观视觉-语言先验与异构级联网络的隧道掌子面裂隙分割及二维地质量化)*

---

## Overview

Automated fracture mapping on drill-and-blast tunnel excavation faces suffers from severe non-rock background clutter (shotcrete arch lining, floor muck/rubble, and drilling jumbos), wide imaging resolution spans (1–48 MP), semantic confusion when prompting frozen vision-language models (VLMs) directly for millimeter-scale cracks, and the gap between binary pixel masks and 2D geological logging.

This repository provides the complete, reproducible three-stage framework and multi-benchmark evaluation suite:

1. **Stage I — Whole-Image Macro VLM + SAM 2 Spatial Prior (`src/stage1_macro_prior/`)**
   - Restricts frozen **CLIPSeg** (`CIDAS/clipseg-rd64-refined`) and **SAM 2 Hiera-L** to whole-image macro scene parsing rather than fine-crack prompting.
   - Computes 4-class mutually exclusive softmax probabilities + interior-EDT/FPS deterministic prompts + 3-factor reliability-weighted soft convex fusion (`w_sam * GaussianCDF(signed EDT) + (1 - w_sam) * margin`) to output a continuous 5-channel spatial prior without hard-crop truncation.
2. **Stage II — Decoupled Heterogeneous Dual-FiLM Cascade (`src/stage2_hetero_cascade/`)**
   - Completely decouples an $O(1)$ whole-image **Swin-Base** global branch ($1024\times 1024$) from a lightweight sliding-window **ConvNeXt-V2-Tiny** local refinement branch ($512\times 512$, 33.71 M parameters).
   - Injects macro spatial priors and global fracture probabilities via zero-initialized residual serial dual-FiLM modulation at mid-to-high decoder scales (1/16, 1/8, 1/4) while isolating shallow layers to preserve thin crack edges, paired with online luminance CLAHE, equal-per-photo balanced sampling, and empty-tile protected composite loss (`wBCE + SoftIoU + Dice + Signed Distance Map`).
3. **Stage III — Sparse CSR Polyline Vectorization & Scale-Invariant 2D Geology (`src/stage3_geology/`)**
   - Builds a corner-resolved sparse foreground Compressed Sparse Row (CSR) skeleton graph for real-time branch decomposition and loop-protected Ramer–Douglas–Peucker (RDP) polyline simplification, exporting standardized GeoJSON/JSON traces compatible with DIPS/UnWedge/GIS workflows.
   - Evaluates scale-invariant dimensionless 2D geological statistics ($E_{P_{21}}, E_{\text{ori}}, E_{\text{len}}, E_{\text{geo}}$) alongside non-rock dilution correction $P_{21,\text{rock}}$.
4. **Multi-Benchmark Suite & External SOTA Zoo (`src/benchmarks/` & `splits/`)**
   - Unified training, inference, and paired 10,000-iteration permutation significance testing across **GeoCrack**, **S2DS**, and **DeepCrack** (plus custom tunnel face manifests), including 9 external baselines (`DeepLabV3+-R50`, `U-Net++-R50`, `MA-Net-R50`, `SegFormer-MiT-B1`, `CrackFormer`, `UPerNet-Swin-Base`, `CLIPSeg-FT`, `SAM2-FT`, and `VLM-HardCrop`).

---

## Repository Structure

```text
TunnelFace-MacroVLM-Cascade/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── splits/                                  # Zero-leakage public benchmark split manifests (relative paths only)
│   ├── geocrack_splits.csv                  # 31 train / 8 val / 10 test (49 rock outcrops, 12–50 MP)
│   ├── s2ds_splits.csv                      # 563 train / 87 val / 93 test (743 concrete images, 1024×1024)
│   └── deepcrack_splits.csv                 # 270 train / 30 val / 237 test (537 close-range crack images)
├── scripts/
│   ├── run_stage1_priors.py                 # CLI: build Stage I 5-channel macro spatial priors (.npz)
│   ├── run_stage3_vectorize.py              # CLI: Stage III CSR polyline vectorization & 2D geology GeoJSON/JSON
│   ├── run_benchmarks.py                    # CLI: prepare / train / stats / audit across public benchmarks
│   └── smoke_test_release.py                # Zero-data automated verification (Stage I/II/III + scale invariance)
└── src/
    ├── stage1_macro_prior/
    │   ├── p1_geometry.py                   # Cache grid sizing
    │   ├── p1_prompts.py                    # Interior-EDT + FPS deterministic prompt generator
    │   ├── p1_engine.py                     # Self-contained frozen CLIPSeg + SAM 2 Hiera-L prior engine
    │   ├── domain_prior_builder.py          # Generalized zero-shot 4-class prior builder (tunnel_face/geocrack/s2ds)
    │   └── cache_whole_priors.py            # Batch Stage I .npz prior builder
    ├── stage2_hetero_cascade/
    │   ├── models_v2.py                     # Base U-Net & multi-scale FiLM modules
    │   ├── losses_v2.py                     # Empty-tile protected wBCE + SoftIoU + Dice + SDM loss
    │   ├── dataset_v2.py                    # Equal-per-photo balanced sampling helpers
    │   ├── baselines_v2.py                  # Core RGB encoder-decoder baselines
    │   ├── dualscale_v3.py                  # FastDualScaleLoss, letterbox/unletterbox, Gaussian stitching, SDM
    │   ├── cascade_v4.py                    # ConvNeXt-V2 dual-FiLM local branch, ASPP-Lite, online CLAHE
    │   └── train_stage2_cascade.py          # Swin-Base whole branch, ModelEMA, LLRD, full Stage II training
    ├── stage3_geology/
    │   ├── skeleton_polylines_v2.py         # Sparse CSR foreground graph splitting + loop-protected RDP
    │   └── stitched_metrics_v2.py           # Native-res metrics, scale-invariant 2D geology errors, P21_rock
    └── benchmarks/
        ├── benchmark_metrics.py             # Unified mIoU, FgIoU, ODS, OIS, CL_1.0, clutter FP density
        ├── sota_models.py                   # 9 external SOTA baselines + proposed heterogeneous cascade zoo
        ├── prepare_open_benchmarks.py       # Public dataset manifest & Stage I prior preparation
        ├── run_cacie_benchmark.py           # Unified multi-benchmark trainer & locked-test evaluator
        ├── eval_paired_stats.py             # 10,000-iter paired permutation test, bootstrap CI & geology audit
        └── audit_stage1_sensitivity_and_vram.py  # Stage I sensitivity sweep, VRAM profiler & 3D relief bounds
```

---

## Installation

Python >= 3.10 and PyTorch >= 2.4 with CUDA are recommended.

```bash
conda create -n tunnelface python=3.10 -y
conda activate tunnelface

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.1)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# Install repository dependencies
pip install -r requirements.txt

# Optional (required for Stage I SAM 2 refinement and SAM2-FT baseline):
pip install git+https://github.com/facebookresearch/sam2.git
```

Download the official Meta SAM 2 Hiera-Large checkpoint (`sam2_hiera_large.pt`) from the [Meta SAM 2 repository](https://github.com/facebookresearch/sam2) if running Stage I SAM 2 refinement or the `sam2_ft` baseline. CLIPSeg (`CIDAS/clipseg-rd64-refined`), ConvNeXt-V2, and Swin-Base weights download automatically from HuggingFace Hub / `timm` (or can be pointed to local offline directories via `--clipseg-source` and `HF_HUB_OFFLINE=1`).

---

## Quick Verification (Zero-Data Smoke Test)

Verify all Stage I/II/III modules, the decoupled Swin-Base $\rightarrow$ ConvNeXt-V2 dual-FiLM forward pass, empty-tile protected composite loss, sparse CSR polyline vectorization, exact uniform scale invariance ($c = 0.0025$ vs. $c = 4.0$, floating-point error $\le 10^{-15}$), paired permutation test, 3D relief error bounds, and all three canonical split CSVs without downloading any dataset:

```bash
python scripts/smoke_test_release.py
```

---

## Reproducing Public Benchmarks

### 1. Download Public Datasets

Download the three open datasets from their official sources and place them under `./data/open_benchmarks/`:

- **GeoCrack** (Yaqoob et al., 2024, *Scientific Data*): place `Original_Images/` and `Edge_Masks/` under `./data/open_benchmarks/GeoCrack/`.
- **S2DS** (Benz & Rodehorst, 2022): place the official zip or extracted `train/`, `val/`, `test/` folders under `./data/open_benchmarks/S2DS/`.
- **DeepCrack** (Liu et al., 2019): place `train_img/`, `train_lab/`, `test_img/`, `test_lab/` under `./data/open_benchmarks/DeepCrack/`.

The exact zero-leakage train/val/test partitions used in the manuscript are fixed in [`splits/geocrack_splits.csv`](splits/geocrack_splits.csv) (31/8/10), [`splits/s2ds_splits.csv`](splits/s2ds_splits.csv) (563/87/93), and [`splits/deepcrack_splits.csv`](splits/deepcrack_splits.csv) (270/30/237).

### 2. Prepare Manifests & Stage I Macro Priors

```bash
python scripts/run_benchmarks.py prepare \
    --dataset all \
    --data-root ./data/open_benchmarks \
    --output-root ./outputs/benchmarks \
    --sam2-checkpoint /path/to/sam2_hiera_large.pt
```

### 3. Train & Evaluate Proposed Method and External Baselines

```bash
# Multi-clutter concrete benchmark (S2DS)
python scripts/run_benchmarks.py train \
    --benchmark s2ds \
    --data-root ./data/open_benchmarks \
    --output-root ./outputs/benchmarks \
    --sam2-checkpoint /path/to/sam2_hiera_large.pt \
    --seed 42

# Close-range crack benchmark (DeepCrack, Stage I disabled to isolate Stage II architecture)
python scripts/run_benchmarks.py train \
    --benchmark deepcrack \
    --data-root ./data/open_benchmarks \
    --output-root ./outputs/benchmarks \
    --seed 42

# Ultra-high-resolution rock outcrop benchmark (GeoCrack, 12-50 MP)
python scripts/run_benchmarks.py train \
    --benchmark geocrack \
    --data-root ./data/open_benchmarks \
    --output-root ./outputs/benchmarks \
    --sam2-checkpoint /path/to/sam2_hiera_large.pt \
    --seed 42
```

### 4. Standalone Stage I, Stage III Vectorization, Paired Significance & Audits

```bash
# Stage I: build 5-channel macro spatial priors on a folder of tunnel face images
python scripts/run_stage1_priors.py \
    --input /path/to/images \
    --output-dir ./outputs/priors \
    --domain tunnel_face \
    --sam2-checkpoint /path/to/sam2_hiera_large.pt

# Stage III: sparse CSR polyline vectorization -> GeoJSON + 2D geological statistics (P21, P21_rock)
python scripts/run_stage3_vectorize.py \
    --mask ./pred_mask.png \
    --prior-npz ./outputs/priors/sample.npz \
    --scale-m-per-px 0.0045 \
    --output-prefix ./outputs/sample_fractures

# 10,000-iteration paired permutation significance test between two benchmark runs
python scripts/run_benchmarks.py stats \
    --json-a ./outputs/benchmarks/s2ds/hetero_cascade_vlm__s42/per_photo_test_cal.json \
    --json-b ./outputs/benchmarks/s2ds/upernet_swin_base__s42/per_photo_test_cal.json \
    --metric binary_miou

# Closed-form 3D blast-relief perspective error bounds (and optional Stage I sensitivity / VRAM audit)
python scripts/run_benchmarks.py audit --only-3d-bounds --output-dir ./outputs/audits
```

---

## Headline Results Summary

### Cross-Domain Public Benchmarks (Test Set)

| Method | GeoCrack mIoU / $CL_{1.0}$ (%) | S2DS mIoU / OIS (%) / Clutter FP (‰ ↓) | DeepCrack mIoU / FgIoU / $CL_{1.0}$ (%) |
| :--- | :---: | :---: | :---: |
| DeepLabV3+-R50 | 56.37 / 77.53 | 75.56 / 79.49 / 0.1074 | 82.58 / 66.88 / 90.03 |
| U-Net++-R50 | **62.55** / 88.50 | 76.29 / 73.64 / 0.1076 | 85.59 / 72.50 / 91.41 |
| MA-Net-R50 | 61.22 / 88.37 | 78.11 / 79.80 / 0.0624 | 84.90 / 71.26 / 90.95 |
| SegFormer-MiT-B1 | 56.92 / 82.72 | 60.83 / 52.33 / 0.4885 | 84.12 / 69.76 / 91.49 |
| CrackFormer | 60.81 / 84.89 | 69.07 / 69.02 / 0.5579 | 86.41 / 74.09 / 91.68 |
| UPerNet-Swin-Base | 56.78 / 83.66 | 79.59 / 72.81 / **0.0000** | 85.78 / 72.83 / 93.02 |
| CLIPSeg-FT | 50.15 / 43.98 | 71.65 / 79.21 / 0.5787 | 79.27 / 60.56 / 88.81 |
| SAM2-FT | 61.50 / **89.29** | 72.11 / 84.16 / 0.0606 | 85.77 / 72.97 / 91.88 |
| VLM-HardCrop-ConvNeXt-V2 | 57.31 / 71.84 | 75.74 / 68.41 / 0.0098 | — |
| **Proposed Heterogeneous Cascade** | 60.94 / 89.12 | **86.16** / **92.82** / **0.0002** | **86.63** / **74.50** / **93.04** |

### Tunnel Excavation Face Dataset (3-Seed Test Evaluation)

| Metric | Proposed (3-Seed) | Best External Baseline |
| :--- | :---: | :---: |
| Validation Macro mIoU (%) | **63.99 ± 0.23** | 61.38 ± 0.43 (VLM-HardCrop) |
| Test Macro mIoU (%) | **59.43 ± 0.25** | 58.75 ± 0.28 (UPerNet-Swin-Base) |
| Test OIS (%) | **37.07** | 34.29 (UPerNet-Swin-Base) |
| Test Non-Rock FP Density (‰ ↓) | **0.168 ± 0.019** | 0.186 ± 0.087 (UPerNet-Swin-Base, excl. hard-zero) |
| Sequential-Offload Peak GPU VRAM (GB) | **1.28** | 1.12 (SAM2-FT, tile only) |
| End-to-End Runtime (1–48 MP, single GPU) | **1.57–8.41 s** | — |

---

## Data Availability

All source code for Stage I whole-image macro spatial prior generation, Stage II decoupled heterogeneous cascade training and inference, Stage III sparse CSR polyline vectorization and 2D geological quantification, as well as the zero-leakage relative split manifests (`splits/*.csv`) and evaluation scripts for **GeoCrack**, **S2DS**, and **DeepCrack**, are openly shared in this repository. Raw engineering site photographs from the proprietary tunnel excavation face dataset are restricted by project confidentiality agreements and are not included in this repository; anonymized fracture vector ledgers and representative evaluation samples are available from the corresponding author upon reasonable academic request.

---

## Citation

If you find this code or the zero-leakage benchmark splits useful in your research, please cite:

```bibtex
@article{TunnelFaceMacroVLMCascade2026,
  title   = {Tunnel Face Fracture Segmentation and 2D Geological Quantification Using Macro Vision-Language Priors and a Heterogeneous Cascade Network},
  author  = {Authors},
  journal = {Computer-Aided Civil and Infrastructure Engineering},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
