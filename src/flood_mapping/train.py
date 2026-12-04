"""Command-line entry point for MSCA-EviNet training.

Run from the repository root:
    python -m flood_mapping.train
or:
    python src/flood_mapping/train.py
"""
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from flood_mapping.engine import run_all


def main():
    return run_all()


if __name__ == "__main__":
    TRAINING_RESULTS = main()
