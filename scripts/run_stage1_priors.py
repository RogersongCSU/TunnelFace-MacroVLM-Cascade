"""CLI Entrypoint: Build Stage I Whole-Image 5-Channel VLM + SAM 2 Macro Spatial Priors.

Example:
    python scripts/run_stage1_priors.py \
        --input ./data/face.jpg \
        --output-dir ./outputs/priors \
        --domain tunnel_face --engine auto \
        --sam2-checkpoint weights/sam2_hiera_large.pt
"""
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (SRC_DIR, SRC_DIR / "stage1_macro_prior"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cache_whole_priors import main


if __name__ == "__main__":
    main()
