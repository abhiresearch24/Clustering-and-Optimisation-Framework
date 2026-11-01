"""Local SHAP analysis of the 20 TOPSIS-optimal operating points, averaged by size regime.

Trains one LightGBM surrogate per target (eta_c, R_f, eta_col) on all seven inputs,
explains each optimum of Supplementary Table S4 with exact TreeSHAP, then averages the
local SHAP values over the optima in each particle-size regime. Input features are never
averaged; only the per-point attributions are.

Run from the project root:
    python scripts/shap/optima_shap.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from clustering_optimization_framework.config import RAW_DATA_DIR
from regimes import FEATURE_LABELS, MODEL_PATH, REGIMES, load_optima, to_markdown, tree_shap
from regimes import SHAP_DIR as OUTPUT_DIR

TRAINING_DATA = RAW_DATA_DIR / "unsupervised_learning_true_data_1.csv"

# Short name -> column in the training CSV. Order is the training feature order.
FEATURES = {
    "D": r"$\mathbf{D}$",
    "vf": r"$\mathbf{V_f}$",
    "V": r"$\mathbf{V}$",
    "Qp": r"$\mathbf{Q_p}$",
    "Qp_mp": r"$\mathbf{Q_p/m_p}$",
    "dp": r"$\mathbf{d_p}$",
    "N": r"$\mathbf{N}$",
}
TARGETS = {
    "eta_c": r"$\mathbf{\eta_c}$",
    "R_f": r"$\mathbf{R_f}$",
    "eta_col": "Collection_efficiency",
}
TARGET_LABELS = {"eta_c": r"$\eta_c$", "R_f": r"$R_f$", "eta_col": r"$\eta_{col}$"}

# Okabe-Ito colours (colourblind-safe).
REGIME_COLORS = {
    "Small": "#0072B2",
    "Peak-capture": "#E69F00",
    "Intermediate": "#009E73",
    "Large": "#CC79A7",
}

RANDOM_STATE = 82

# Hyperparameters and test fractions of the original notebook surrogates.
PARAMS = {
    "eta_c": {
        "n_estimators": 189, "max_depth": 6, "learning_rate": 0.059525,
        "min_child_weight": 2, "num_leaves": 36, "subsample": 0.65974,
        "colsample_bytree": 0.7248, "reg_alpha": 0.310214, "reg_lambda": 0.52988,
        "min_child_samples": 30,
    },
    "R_f": {
        "n_estimators": 288, "max_depth": 12, "learning_rate": 0.0297246828,
        "min_child_weight": 2, "num_leaves": 37, "subsample": 0.553273161,
        "colsample_bytree": 0.858175, "reg_alpha": 0.10222422, "reg_lambda": 0.8043665353,
        "min_child_samples": 13,
    },
    "eta_col": {
        "n_estimators": 141, "max_depth": 8, "learning_rate": 0.0821892,
        "min_child_weight": 2, "num_leaves": 20, "subsample": 0.7548,
        "colsample_bytree": 0.73142, "reg_alpha": 0.29480, "reg_lambda": 0.33849,
        "min_child_samples": 14,
    },
}
TEST_SIZE = {"eta_c": 0.3, "R_f": 0.2, "eta_col": 0.2}


def train_models(data: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """One LightGBM per target on standard-scaled inputs, as in the original notebook."""
    x = data[list(FEATURES.values())].set_axis(list(FEATURES), axis=1)
    bundles, rows = {}, []
    for target, column in TARGETS.items():
        x_train, x_test, y_train, y_test = train_test_split(
            x, data[column], test_size=TEST_SIZE[target], random_state=RANDOM_STATE
        )
        scaler = StandardScaler().fit(x_train)
        model = lgb.LGBMRegressor(**PARAMS[target], random_state=RANDOM_STATE, verbosity=-1)
        model.fit(scaler.transform(x_train), y_train)
        for split, xs, ys in (("train", x_train, y_train), ("test", x_test, y_test)):
            pred = model.predict(scaler.transform(xs))
            rows.append({"target": target, "split": split, "n": len(ys),
                         "r2": r2_score(ys, pred), "mae": mean_absolute_error(ys, pred)})
        bundles[target] = {"model": model, "scaler": scaler, "features": list(FEATURES)}
    return bundles, pd.DataFrame(rows)


def explain(bundles: dict, optima: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Local TreeSHAP values for every optimum, with prediction and additivity checks."""
    x = optima[list(FEATURES)]
    local_rows, base_values, check_rows = [], {}, []
    for target, bundle in bundles.items():
        values, base, prediction = tree_shap(bundle, x, target)
        residual = base + values.sum(axis=1) - prediction
        base_values[target] = base
        for i, (_, row) in enumerate(optima.iterrows()):
            check_rows.append({"target": target, "bin": row["bin"], "regime": row["regime"],
                               "stored": row[target], "predicted": prediction[i],
                               "abs_diff": abs(prediction[i] - row[target]),
                               "additivity_residual": residual[i]})
            for j, feature in enumerate(FEATURES):
                local_rows.append({"target": target, "bin": row["bin"], "regime": row["regime"],
                                   "dp": row["dp"], "feature": feature,
                                   "feature_value": row[feature], "shap": values[i, j]})
    return pd.DataFrame(local_rows), base_values, pd.DataFrame(check_rows)


def regime_summary(local: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample std (ddof=1) of local SHAP values per target, regime and feature."""
    summary = (
        local.groupby(["target", "regime", "feature"], sort=False)["shap"]
        .agg(mean_shap="mean", std_shap="std", n_points="count")
        .reset_index()
    )
    summary["regime"] = pd.Categorical(summary["regime"], list(REGIMES), ordered=True)
    summary["feature"] = pd.Categorical(summary["feature"], list(FEATURES), ordered=True)
    summary["target"] = pd.Categorical(summary["target"], list(TARGETS), ordered=True)
    return summary.sort_values(["target", "regime", "feature"]).reset_index(drop=True)


def plot_regime_bars(summary: pd.DataFrame, targets: list[str], path_stem: Path) -> None:
    """Grouped bars: one group per feature, one bar per regime, error bar = std over bins."""
    fig, axes = plt.subplots(1, len(targets), figsize=(7.0 if len(targets) > 1 else 3.6, 3.0),
                             sharey=False, constrained_layout=True, squeeze=False)
    positions = np.arange(len(FEATURES))
    width = 0.2
    for k, (ax, target) in enumerate(zip(axes[0], targets)):
        block = summary[summary["target"] == target]
        for r, regime in enumerate(REGIMES):
            rows = block[block["regime"] == regime].set_index("feature").loc[list(FEATURES)]
            ax.bar(positions + (r - 1.5) * width, rows["mean_shap"], width,
                   yerr=rows["std_shap"].fillna(0), capsize=1.5, color=REGIME_COLORS[regime],
                   error_kw={"elinewidth": 0.7, "capthick": 0.7}, label=regime)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(positions, [FEATURE_LABELS[f] for f in FEATURES])
        ax.set_ylabel("Mean SHAP value")
        panel = f"({chr(ord('a') + k)}) " if len(targets) > 1 else ""
        ax.set_title(f"{panel}{TARGET_LABELS[target]}", loc="left")
        ax.grid(axis="y", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    for suffix in (".pdf", ".png"):
        fig.savefig(path_stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


def plot_local_heatmaps(local: pd.DataFrame, path_stem: Path) -> None:
    """Every optimum's local SHAP vector, one panel per target (Supplementary)."""
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(10.5, 5.2), constrained_layout=True)
    bins = local["bin"].drop_duplicates().tolist()
    for ax, target in zip(axes, TARGETS):
        grid = (local[local["target"] == target]
                .pivot(index="bin", columns="feature", values="shap")
                .loc[bins, list(FEATURES)])
        limit = np.abs(grid.to_numpy()).max()
        image = ax.imshow(grid.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(FEATURES)), [FEATURE_LABELS[f] for f in FEATURES], rotation=45)
        ax.set_yticks(range(len(bins)), bins if ax is axes[0] else [""] * len(bins))
        ax.set_title(TARGET_LABELS[target])
        for boundary in np.cumsum([3, 4, 6])[:3] - 0.5:
            ax.axhline(boundary, color="black", lw=0.8)
        fig.colorbar(image, ax=ax, shrink=0.8, label="SHAP value")
    axes[0].set_ylabel(r"$d_p$ bin ($\mu$m)")
    for suffix in (".pdf", ".png"):
        fig.savefig(path_stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


def plot_waterfalls(local: pd.DataFrame, base_values: dict, optima: pd.DataFrame) -> list[dict]:
    """One waterfall per regime and target, for the optimum with dp closest to the regime median."""
    chosen = []
    for regime in REGIMES:
        members = optima[optima["regime"] == regime]
        median = members["dp"].median()
        row = members.loc[(members["dp"] - median).abs().idxmin()]
        chosen.append({"regime": regime, "bin": row["bin"], "dp": row["dp"], "regime_median_dp": median})
        for target in TARGETS:
            point = local[(local["target"] == target) & (local["bin"] == row["bin"])].set_index("feature")
            point = point.loc[list(FEATURES)]
            # Q_p is shown in fC so the waterfall's 3-decimal labels do not round it to 0.
            display_values = point["feature_value"].to_numpy(dtype=float)
            display_values[list(FEATURES).index("Qp")] *= 1e15
            names = [FEATURE_LABELS[f] + (" (fC)" if f == "Qp" else "") for f in FEATURES]
            explanation = shap.Explanation(
                values=point["shap"].to_numpy(),
                base_values=base_values[target],
                data=display_values,
                feature_names=names,
            )
            shap.plots.waterfall(explanation, max_display=len(FEATURES), show=False)
            fig = plt.gcf()
            fig.set_size_inches(5.5, 3.6)
            fig.suptitle(f"{TARGET_LABELS[target]}, {regime} regime (bin {row['bin']} µm)",
                         fontsize=10, y=1.06)
            fig.savefig(OUTPUT_DIR / f"waterfall_{target}_{regime}.pdf", bbox_inches="tight")
            plt.close(fig)
    return chosen


def write_report(summary, base_values, metrics, checks, chosen, out_of_range) -> None:
    lines = ["# Regime-averaged local SHAP analysis of the TOPSIS optima", ""]
    lines += ["Surrogates: one LightGBM per target, 7 inputs (D, v_f, V, Q_p, Q_p/m_p, d_p, N), "
              "StandardScaler fitted on the training split, original notebook hyperparameters, "
              f"random_state={RANDOM_STATE}. SHAP: `shap.TreeExplainer` defaults "
              "(tree-path-dependent), exact TreeSHAP on the scaled inputs. Regime statistics are "
              "the mean and sample standard deviation (ddof=1) of the per-optimum SHAP values.", ""]

    lines += ["## Surrogate accuracy", "", to_markdown(metrics, "{:.4f}"), ""]
    lines += ["## Base values (expected model output)", ""]
    lines += [f"- {t}: {v:.4f}" for t, v in base_values.items()] + [""]

    agreement = checks.groupby("target")["abs_diff"].agg(["mean", "max"]).reset_index()
    agreement.columns = ["target", "mean |pred - stored|", "max |pred - stored|"]
    lines += ["## Prediction check against Table S4", "",
              "The stored values come from the paper's surrogate; these models are new 7-input "
              "fits, so exact agreement is not expected.", "",
              to_markdown(agreement, "{:.4f}"), "",
              f"SHAP additivity (base + sum SHAP = prediction) holds for every point: max residual "
              f"{checks['additivity_residual'].abs().max():.1e}.", ""]
    if out_of_range:
        lines += ["Inputs outside the training range (trees extrapolate flat beyond it):", ""]
        lines += [f"- {item}" for item in out_of_range] + [""]

    lines += ["## Top 3 features per regime (by |mean SHAP|)", ""]
    for regime in REGIMES:
        lines.append(f"**{regime}**")
        for target in TARGETS:
            block = summary[(summary["target"] == target) & (summary["regime"] == regime)]
            top = block.reindex(block["mean_shap"].abs().sort_values(ascending=False).index).head(3)
            items = ", ".join(f"{FEATURE_LABELS[f]} {m:+.4f}" for f, m in zip(top["feature"], top["mean_shap"]))
            lines.append(f"- {target}: {items}")
        lines.append("")

    lines += ["## d_p contribution to R_f", ""]
    dp_rf = summary[(summary["target"] == "R_f") & (summary["feature"] == "dp")]
    for _, row in dp_rf.iterrows():
        sign = "negative" if row["mean_shap"] < 0 else "positive"
        lines.append(f"- {row['regime']}: {row['mean_shap']:+.4f} ± {row['std_shap']:.4f} ({sign}, n={row['n_points']})")
    lines.append("")

    lines += ["## Waterfall representatives (d_p closest to regime median)", ""]
    lines += [f"- {c['regime']}: bin {c['bin']} (d_p = {c['dp']:.4f}, median {c['regime_median_dp']:.4f})"
              for c in chosen] + [""]

    table = summary.copy()
    table[["target", "regime", "feature"]] = table[["target", "regime", "feature"]].astype(str)
    lines += ["## Regime summary table", "", to_markdown(table), ""]
    (OUTPUT_DIR / "shap_regime_report.md").write_text("\n".join(lines))


def main() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})

    data = pd.read_csv(TRAINING_DATA)
    optima = load_optima()

    bundles, metrics = train_models(data)
    joblib.dump(bundles, MODEL_PATH)
    print(metrics.to_string(index=False))

    out_of_range = []
    for short, column in FEATURES.items():
        low, high = data[column].min(), data[column].max()
        outside = optima[(optima[short] < low) | (optima[short] > high)]
        if len(outside):
            out_of_range.append(f"{short}: bins {', '.join(outside['bin'])} "
                                f"(training range {low:.4g} to {high:.4g})")

    local, base_values, checks = explain(bundles, optima)
    print("\nBase values:", {t: round(v, 4) for t, v in base_values.items()})
    print("\nPrediction check (stored vs surrogate):")
    print(checks.pivot(index="bin", columns="target", values="abs_diff").loc[optima["bin"]].round(4).to_string())

    summary = regime_summary(local)
    local.to_csv(OUTPUT_DIR / "shap_local_values.csv", index=False)
    checks.to_csv(OUTPUT_DIR / "prediction_check.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "shap_regime_summary.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    plot_regime_bars(summary, ["eta_c", "R_f"], OUTPUT_DIR / "shap_regimes")
    plot_regime_bars(summary, ["eta_col"], OUTPUT_DIR / "shap_regimes_eta_col")
    plot_local_heatmaps(local, OUTPUT_DIR / "shap_local_heatmap")
    chosen = plot_waterfalls(local, base_values, optima)
    write_report(summary, base_values, metrics, checks, chosen, out_of_range)
    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
