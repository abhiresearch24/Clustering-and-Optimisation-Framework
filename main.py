"""Command-line entry point for the clustering and optimisation framework."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from clustering_optimization_framework.pipeline import main


if __name__ == "__main__":
    main()
