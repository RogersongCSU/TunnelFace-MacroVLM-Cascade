"""CLI Entrypoint: Prepare & Run Multi-Benchmark Training and Evaluation (GeoCrack, S2DS, DeepCrack).

Examples:
    # Step 1: Prepare manifests & Stage I priors from fixed splits
    python scripts/run_benchmarks.py prepare \
        --dataset all \
        --data-root ./data/open_benchmarks \
        --output-root ./outputs/benchmarks \
        --sam2-checkpoint weights/sam2_hiera_large.pt

    # Step 2: Train & evaluate proposed heterogeneous cascade + external SOTA baselines
    python scripts/run_benchmarks.py train \
        --benchmark s2ds \
        --data-root ./data/open_benchmarks \
        --output-root ./outputs/benchmarks \
        --sam2-checkpoint weights/sam2_hiera_large.pt --seed 42
"""
from __future__ import annotations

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


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python scripts/run_benchmarks.py {prepare|train|stats|audit} [args...]")
        sys.exit(0)
    cmd = sys.argv[1]
    rest = sys.argv[2:]
    if cmd == "prepare":
        from prepare_open_benchmarks import main as sub_main
        sub_main(rest)
    elif cmd == "train":
        sys.argv = [sys.argv[0]] + rest
        from run_cacie_benchmark import main as sub_main
        sub_main()
    elif cmd == "stats":
        from eval_paired_stats import main as sub_main
        sub_main(rest)
    elif cmd == "audit":
        sys.argv = [sys.argv[0]] + rest
        from audit_stage1_sensitivity_and_vram import main as sub_main
        sub_main()
    else:
        raise SystemExit(f"Unknown subcommand {cmd!r}; expected one of: prepare, train, stats, audit")


if __name__ == "__main__":
    main()
