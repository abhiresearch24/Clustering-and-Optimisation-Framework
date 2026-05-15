"""Project-level constants and default column names."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TARGET_COLLISION = r"$\mathbf{\eta_c}$"
TARGET_REBOUND = r"$\mathbf{R_f}$"
TARGET_COLLECTION = r"$\mathbf{\eta_{col}}$"
CHARGE_TO_MASS = r"$\mathbf{Q_p/m_p}$"

DEFAULT_TARGET_COLUMNS = [
    TARGET_COLLISION,
    TARGET_REBOUND,
    TARGET_COLLECTION,
    CHARGE_TO_MASS,
]
