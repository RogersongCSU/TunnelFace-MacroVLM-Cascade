"""Five-fold nested tunnel-face training and evaluation for user-provided data."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmarks.run_tunnel_5fold_cv import main


if __name__ == "__main__":
    main()
