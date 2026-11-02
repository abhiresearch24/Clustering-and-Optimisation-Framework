"""Shared definitions of the regime-level SHAP analysis of the Table S4 TOPSIS optima.

Imported by optima_shap.py and regime_waterfalls.py (run them from this folder or by path).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from clustering_optimization_framework.config import DATA_DIR, OUTPUT_DIR

OPTIMA_TABLE = DATA_DIR / "reference" / "optima_table_s4.csv"
SHAP_DIR = OUTPUT_DIR / "shap"
MODEL_PATH = SHAP_DIR / "models" / "lightgbm_7inputs.joblib"

FEATURE_LABELS = {
    "D": r"$D$",
    "vf": r"$v_f$",
    "V": r"$V$",
    "Qp": r"$Q_p$",
    "Qp_mp": r"$Q_p/m_p$",
    "dp": r"$d_p$",
    "N": r"$N$",
}
# Particle-size regimes (d_p range in um); the last one includes its upper end.
REGIMES = {
    "Small": (0.5, 1.5),
    "Peak-capture": (1.5, 3.5),
    "Intermediate": (3.5, 6.5),
    "Large": (6.5, 10.0),
}
ADDITIVITY_TOL = 1e-6


def assign_regime(row: pd.Series) -> str:
    """Regime from the size-bin label if present, otherwise from dp."""
    if isinstance(row.get("bin"), str) and "-" in row["bin"]:
        size = float(row["bin"].split("-")[0])
    else:
        size = float(row["dp"])
    for regime, (low, high) in REGIMES.items():
        if low <= size < high or (regime == "Large" and size == high):
            return regime
    raise ValueError(f"dp {size} is outside every regime")


def load_optima() -> pd.DataFrame:
    optima = pd.read_csv(OPTIMA_TABLE)
    optima["regime"] = optima.apply(assign_regime, axis=1)
    return optima


def tree_shap(bundle: dict, x: pd.DataFrame, target: str) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact TreeSHAP values, base value and prediction of a {model, scaler} bundle.

    Raises if the SHAP values do not add up to the model prediction.
    """
    x_scaled = bundle["scaler"].transform(x)
    explainer = shap.TreeExplainer(bundle["model"])
    values = explainer.shap_values(x_scaled)
    base = float(np.ravel(explainer.expected_value)[0])
    prediction = bundle["model"].predict(x_scaled)
    residual = np.abs(base + values.sum(axis=1) - prediction).max()
    if residual > ADDITIVITY_TOL:
        raise RuntimeError(f"SHAP additivity failed for {target}: max residual {residual:.2e}")
    return values, base, prediction


def to_markdown(frame: pd.DataFrame, floatfmt: str = "{:+.4f}") -> str:
    """Minimal markdown table (avoids the optional tabulate dependency)."""
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "|".join("---" for _ in frame.columns) + "|"]
    for row in frame.itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
