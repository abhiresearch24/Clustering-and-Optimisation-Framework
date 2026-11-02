"""Regime-level SHAP waterfall figures from all TOPSIS optima in each particle-size regime.

For every regime and target (eta_c, R_f) the local TreeSHAP vectors of the regime's optima
are averaged. The waterfall shows that mean SHAP vector on the explainer's base value, so
f(x) is the mean surrogate prediction over the regime's optima. The mean raw feature values
appear only as text labels: the model is never evaluated at an averaged operating point.

Uses the 7-input LightGBM surrogates saved by optima_shap.py (no retraining).

Run from the project root:
    python scripts/shap/regime_waterfalls.py --accept-surrogate-mismatch
"""

from __future__ import annotations

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from clustering_optimization_framework.config import OUTPUT_DIR as PROJECT_OUTPUT_DIR
from regimes import ADDITIVITY_TOL, FEATURE_LABELS, MODEL_PATH, REGIMES, load_optima, to_markdown, tree_shap

OUTPUT_DIR = PROJECT_OUTPUT_DIR / "shap_regimes"

TARGETS = ["eta_c", "R_f"]
TARGET_TITLES = {
    "eta_c": r"Collision efficiency ($\eta_c$)",
    "R_f": r"Rebound fraction ($R_f$)",
}
# Display formats for the mean raw feature values (labels only).
FEATURE_FORMATS = {
    "D": lambda v: f"{v:.2f} mm",
    "vf": lambda v: f"{v:.3f} m/s",
    "V": lambda v: f"{v / 1000:.1f} kV",
    "Qp": lambda v: f"{v:.1e} C",
    "Qp_mp": lambda v: f"{v:.3g} C/kg",
    "dp": lambda v: f"{v:.2f} µm",
    "N": lambda v: f"{v:.0f}",
}
FILE_TAGS = {"Small": "Small", "Peak-capture": "PeakCapture",
             "Intermediate": "Intermediate", "Large": "Large"}

ROUNDING_TOL = 5e-3  # CSV values have four decimals; anything beyond this is a real mismatch
PANEL_SIZE = (8.0, 5.0)  # shap's own waterfall size for 7 features (8 x (7 * 0.5 + 1.5))


def local_shap(bundles: dict, optima: pd.DataFrame, features: list[str]):
    """Per-optimum TreeSHAP values, base values and predictions for each target."""
    results = {}
    for target in TARGETS:
        values, base, prediction = tree_shap(bundles[target], optima[features], target)
        results[target] = {
            "values": pd.DataFrame(values, columns=features, index=optima.index),
            "base": base,
            "prediction": pd.Series(prediction, index=optima.index),
        }
    return results


def check_predictions(results: dict, optima: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        diff = results[target]["prediction"] - optima[target]
        rows += [{"target": target, "bin": b, "stored": s, "predicted": p, "abs_diff": abs(d)}
                 for b, s, p, d in zip(optima["bin"], optima[target], results[target]["prediction"], diff)]
    return pd.DataFrame(rows)


def regime_summary(results: dict, optima: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        values, base = results[target]["values"], results[target]["base"]
        for regime in REGIMES:
            members = optima["regime"] == regime
            block = values[members]
            mean_prediction = float(results[target]["prediction"][members].mean())
            for feature in features:
                column = block[feature]
                rows.append({
                    "target": target, "regime": regime, "feature": feature,
                    "mean_shap": column.mean(), "std_shap": column.std(ddof=1),
                    "n_points": len(column),
                    "n_positive": int((column > 0).sum()), "n_negative": int((column < 0).sum()),
                    "base_value": base, "mean_prediction": mean_prediction,
                })
    return pd.DataFrame(rows)


def draw_waterfall(ax, explanation: shap.Explanation, n_features: int) -> None:
    """shap.plots.waterfall on a given axis, without letting it resize the shared figure."""
    fig = ax.figure
    plt.figure(fig.number)
    plt.sca(ax)
    fig.set_size_inches = lambda *args, **kwargs: None  # waterfall forces 8 in width otherwise
    try:
        shap.plots.waterfall(explanation, max_display=n_features, show=False)
    finally:
        del fig.set_size_inches


def plot_regime(regime: str, summary: pd.DataFrame, optima: pd.DataFrame, features: list[str]) -> list[dict]:
    low, high = REGIMES[regime]
    members = optima[optima["regime"] == regime]
    labels = np.array([FEATURE_FORMATS[f](members[f].mean()) for f in features], dtype=object)

    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL_SIZE[0], PANEL_SIZE[1]))
    checks = []
    for k, (ax, target) in enumerate(zip(axes, TARGETS)):
        block = summary[(summary["target"] == target) & (summary["regime"] == regime)].set_index("feature")
        mean_shap = block.loc[features, "mean_shap"].to_numpy()
        base = float(block["base_value"].iloc[0])
        mean_prediction = float(block["mean_prediction"].iloc[0])
        fx = base + mean_shap.sum()
        if abs(fx - mean_prediction) > ADDITIVITY_TOL:
            raise RuntimeError(f"{regime}/{target}: f(x) {fx:.6f} != mean prediction {mean_prediction:.6f}")
        checks.append({"regime": regime, "target": target, "base": base, "f_x": fx,
                       "mean_prediction": mean_prediction})

        explanation = shap.Explanation(
            values=mean_shap,
            base_values=base,
            data=labels,  # pre-formatted strings: display only
            feature_names=[FEATURE_LABELS[f] for f in features],
        )
        draw_waterfall(ax, explanation, len(features))
        ax.set_title(f"{TARGET_TITLES[target]}\n({regime} regime, $d_p$: {low:g}-{high:g} µm)",
                     fontsize=13, pad=34)
        ax.text(-0.02, 1.2, f"({chr(ord('a') + k)})", transform=ax.transAxes,
                fontsize=14, fontweight="bold", ha="right", va="bottom")

    fig.subplots_adjust(left=0.13, right=0.98, wspace=0.55, top=0.78, bottom=0.08)
    stem = OUTPUT_DIR / f"shap_waterfall_{FILE_TAGS[regime]}"
    for suffix in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return checks


def write_report(summary: pd.DataFrame, checks: pd.DataFrame, fx_checks: pd.DataFrame,
                 optima: pd.DataFrame) -> None:
    lines = ["# Regime-level SHAP waterfalls", "",
             "Mean of per-optimum TreeSHAP values over all TOPSIS optima in each regime. "
             "f(x) = base + sum(mean SHAP) = mean surrogate prediction over the regime's optima. "
             "Feature values on the plots are regime means of the raw inputs, shown as labels only.", ""]

    agreement = checks.groupby("target")["abs_diff"].agg(["mean", "max"])
    lines += ["## Surrogate vs Table S4", ""]
    lines += [f"- {t}: mean |pred - stored| {r['mean']:.4f}, max {r['max']:.4f}" for t, r in agreement.iterrows()]
    worst = checks.sort_values("abs_diff", ascending=False).head(5)
    lines += ["", "Largest differences:", "", to_markdown(worst.round(4)), ""]

    lines += ["## Base values and f(x)", "", to_markdown(fx_checks.round(4)), ""]

    lines += ["## Features ranked by |mean SHAP|", "",
              "Std is the sample std (ddof=1) across the regime's bins. "
              "\"mixed\" = the feature's SHAP sign is not the same in every bin of the regime.", ""]
    for regime in REGIMES:
        n = int((optima["regime"] == regime).sum())
        lines.append(f"### {regime} ({n} optima)")
        for target in TARGETS:
            block = summary[(summary["target"] == target) & (summary["regime"] == regime)]
            block = block.reindex(block["mean_shap"].abs().sort_values(ascending=False).index)
            lines += ["", f"**{target}**", "", "| rank | feature | mean SHAP | std | sign across bins |",
                      "|---|---|---|---|---|"]
            for rank, row in enumerate(block.itertuples(), start=1):
                consistent = row.n_positive == row.n_points or row.n_negative == row.n_points
                sign = "consistent" if consistent else f"mixed ({row.n_positive}+ / {row.n_negative}-)"
                lines.append(f"| {rank} | {row.feature} | {row.mean_shap:+.4f} | {row.std_shap:.4f} | {sign} |")
        lines.append("")

    lines += ["## d_p contribution to R_f", ""]
    dp = summary[(summary["target"] == "R_f") & (summary["feature"] == "dp")]
    for row in dp.itertuples():
        lines.append(f"- {row.regime}: {row.mean_shap:+.4f} ± {row.std_shap:.4f} "
                     f"({row.n_negative} of {row.n_points} bins negative, {row.n_positive} positive)")
    lines.append("")
    (OUTPUT_DIR / "shap_regime_report.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--accept-surrogate-mismatch", action="store_true",
                        help="Continue when surrogate predictions differ from Table S4 beyond rounding.")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bundles = joblib.load(MODEL_PATH)
    features = bundles["eta_c"]["features"]
    if bundles["R_f"]["features"] != features:
        raise RuntimeError("eta_c and R_f models use different feature orders")
    optima = load_optima()
    print("Feature order:", features)
    print("Optima per regime:", optima["regime"].value_counts().reindex(list(REGIMES)).to_dict())

    results = local_shap(bundles, optima, features)
    checks = check_predictions(results, optima)
    checks.to_csv(OUTPUT_DIR / "prediction_check.csv", index=False)
    worst = checks.groupby("target")["abs_diff"].max()
    print("\nmax |pred - stored|:", worst.round(4).to_dict())
    if (worst > ROUNDING_TOL).any() and not args.accept_surrogate_mismatch:
        raise SystemExit("Surrogate predictions differ from Table S4 beyond rounding. "
                         "See prediction_check.csv; rerun with --accept-surrogate-mismatch to continue.")

    summary = regime_summary(results, optima, features)
    summary.drop(columns=["n_positive", "n_negative"]).to_csv(OUTPUT_DIR / "shap_regime_summary.csv", index=False)

    fx_checks = pd.DataFrame([c for regime in REGIMES for c in plot_regime(regime, summary, optima, features)])
    print("\nbase + sum(mean SHAP) vs mean prediction:")
    print(fx_checks.to_string(index=False, float_format="%.6f"))
    write_report(summary, checks, fx_checks, optima)
    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
