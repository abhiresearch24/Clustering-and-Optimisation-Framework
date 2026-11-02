"""Project-level constants and default column names.

Paths default to the repository layout (``data/`` and ``outputs/`` next to ``src/``). When
the package is installed elsewhere they fall back to the current working directory, and
each can be overridden with the ``COF_PROJECT_ROOT``, ``COF_DATA_DIR`` or ``COF_OUTPUT_DIR``
environment variables.
"""

import os
from pathlib import Path


def _default_root() -> Path:
    repo = Path(__file__).resolve().parents[2]
    return repo if (repo / "pyproject.toml").exists() else Path.cwd()


PROJECT_ROOT = Path(os.environ.get("COF_PROJECT_ROOT", _default_root()))
DATA_DIR = Path(os.environ.get("COF_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DATA_DIR = DATA_DIR / "raw"
OUTPUT_DIR = Path(os.environ.get("COF_OUTPUT_DIR", PROJECT_ROOT / "outputs"))

TARGET_COLLISION = r"$\mathbf{\eta_c}$"
TARGET_REBOUND = r"$\mathbf{R_f}$"
TARGET_COLLECTION = r"$\mathbf{\eta_{col}}$"
CHARGE_TO_MASS = r"$\mathbf{Q_p/m_p}$"

FEATURE_COLLECTOR_DIAMETER = r"$\mathbf{D}$"
FEATURE_FLOW_VELOCITY = r"$\mathbf{v_f}$"
FEATURE_VOLTAGE = r"$\mathbf{V}$"
FEATURE_CHARGE = r"$\mathbf{Q_p}$"
FEATURE_PARTICLE_DIAMETER = r"$\mathbf{d_p}$"
FEATURE_PARTICLE_COUNT = r"$\mathbf{N}$"

RESPONSE_COLUMNS = [TARGET_COLLISION, TARGET_REBOUND, TARGET_COLLECTION]

# Plain-text names of the targets, used in output column names and file names.
SHORT_NAMES = {TARGET_COLLISION: "eta_c", TARGET_REBOUND: "R_f", TARGET_COLLECTION: "eta_col"}

# Q_p/m_p is derived from Q_p and d_p, so it is dropped from the inputs to avoid leakage.
DEFAULT_TARGET_COLUMNS = [
    TARGET_COLLISION,
    TARGET_REBOUND,
    TARGET_COLLECTION,
    CHARGE_TO_MASS,
]

# Column spellings found in the original datasets, mapped to the canonical names above.
COLUMN_ALIASES = {
    r"$\mathbf{\eta}_{\mathbf{col}}$": TARGET_COLLECTION,
    "Collection_efficiency": TARGET_COLLECTION,
    r"$\mathbf{V_f}$": FEATURE_FLOW_VELOCITY,
}

# Features fully determined by another feature (N is fixed by the particle size class).
# They are not free decision variables during optimisation.
DEPENDENT_FEATURES = {FEATURE_PARTICLE_COUNT: FEATURE_PARTICLE_DIAMETER}

# Features whose feasible range depends on another feature (charge limit per particle size).
CONDITIONAL_BOUND_FEATURES = {FEATURE_CHARGE: FEATURE_PARTICLE_DIAMETER}

# Features searched over their full dataset range even when percentile cluster bounds are used.
FULL_RANGE_FEATURES = [FEATURE_PARTICLE_DIAMETER]
