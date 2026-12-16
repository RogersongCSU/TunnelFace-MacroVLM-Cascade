"""Path bootstrap so sibling subpackages resolve seamlessly from CLI or package imports."""
from __future__ import annotations

from pathlib import Path
import sys

SRC_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SRC_ROOT.parent
SUBDIRS = (
    SRC_ROOT,
    SRC_ROOT / "stage1_macro_prior",
    SRC_ROOT / "stage2_hetero_cascade",
    SRC_ROOT / "stage3_geology",
    SRC_ROOT / "benchmarks",
)


def bootstrap_paths() -> Path:
    for p in SUBDIRS:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    return REPO_ROOT
