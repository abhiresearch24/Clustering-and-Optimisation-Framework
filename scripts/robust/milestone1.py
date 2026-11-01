"""Milestone 1 of the robust optimisation study: surrogates and their uncertainty.

Audits the COMSOL data, holds out whole operating points (D, v_f, V), fits LightGBM and
HistGradientBoosting bootstrap ensembles and a Gaussian process for eta_c and R_f, and
checks on the held-out points whether each surrogate's uncertainty tracks its errors.
It also sweeps V, v_f and q_tilde around selected designs and previews how operating
variability compares with model uncertainty under 1%, 5% and 10% perturbations.
"""

from clustering_optimization_framework.runtime import limit_blas_threads

# One BLAS thread per worker: fits and replicates run in parallel processes.
limit_blas_threads()

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clustering_optimization_framework.config import (  # noqa: E402
    FEATURE_PARTICLE_DIAMETER,
    SHORT_NAMES as SHORT,
    TARGET_COLLECTION,
)
from clustering_optimization_framework.data import save_dataframe  # noqa: E402
from clustering_optimization_framework.robust_optimization import DRIFT_LEVELS as LEVELS, ROBUST_DIR  # noqa: E402
from clustering_optimization_framework.runtime import log  # noqa: E402
from clustering_optimization_framework.uncertainty import (  # noqa: E402
    INPUTS_RAW_CHARGE,
    INPUTS_SURFACE_CHARGE,
    PERTURBED_FEATURES,
    TARGETS,
    DEFAULT_NN_CONFIG,
    DESIGN_COLUMNS,
    BootstrapEnsemble,
    ColumnSurrogate,
    GaussianProcessSurrogate,
    NeuralEnsemble,
    audit_dataset,
    binned_calibration,
    calibrate,
    design_bounds,
    group_labels,
    grouped_split,
    histgb_factory,
    lightgbm_factory,
    load_true_data,
    out_of_fold,
    perturb,
    point_metrics,
    region_labels,
    retention_curve,
    sync_charge,
    tune_gbm,
    uncertainty_metrics,
    variance_decomposition,
)
from clustering_optimization_framework.visualization import save_figure  # noqa: E402

SWEEP_SIZES = (1.0, 4.0, 10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROBUST_DIR / "milestone1")
    parser.add_argument("--members", type=int, default=30)
    parser.add_argument("--tune-iter", type=int, default=30)
    parser.add_argument("--gp-restarts", type=int, default=2)
    parser.add_argument("--nn-members", type=int, default=20)
    parser.add_argument(
        "--nn-config",
        type=json.loads,
        default=DEFAULT_NN_CONFIG,
        help="JSON settings of the NN ensemble (from the grouped-CV grid search).",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--preview-designs", type=int, default=300)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="Tiny settings for a smoke test.")
    args = parser.parse_args()
    if args.quick:
        args.members, args.tune_iter, args.gp_restarts, args.nn_members = 5, 3, 0, 3
        args.preview_designs, args.draws = 40, 16
    return args


def tune_inputs(train: pd.DataFrame, groups: np.ndarray, args) -> tuple[list[str], dict, pd.DataFrame]:
    """Tune LightGBM on both charge inputs, keep the better set, then tune HistGB on it."""
    rows, params = [], {}
    for label, inputs in [("q_tilde", INPUTS_SURFACE_CHARGE), ("Q_p", INPUTS_RAW_CHARGE)]:
        for target in TARGETS:
            best, rmse = tune_gbm("lightgbm", train[inputs].to_numpy(), train[target].to_numpy(), groups, args.tune_iter, args.seed)
            rows.append({"model": "lightgbm", "charge_input": label, "target": SHORT[target], "cv_rmse": rmse, "params": json.dumps(best)})
            params[("lightgbm", label, target)] = best
    table = pd.DataFrame(rows)
    mean_rmse = table.groupby("charge_input")["cv_rmse"].mean()
    chosen = mean_rmse.idxmin()
    inputs = INPUTS_SURFACE_CHARGE if chosen == "q_tilde" else INPUTS_RAW_CHARGE
    for target in TARGETS:
        best, rmse = tune_gbm("histgb", train[inputs].to_numpy(), train[target].to_numpy(), groups, args.tune_iter, args.seed)
        rows.append({"model": "histgb", "charge_input": chosen, "target": SHORT[target], "cv_rmse": rmse, "params": json.dumps(best)})
        params[("histgb", chosen, target)] = best
    table = pd.DataFrame(rows)
    table["chosen_input"] = chosen
    chosen_params = {(model, target): params[(model, chosen, target)] for model in ("lightgbm", "histgb") for target in TARGETS}
    return inputs, chosen_params, table


def surrogate_builders(params: dict, target: str, inputs: list[str], args) -> dict:
    """Tree ensembles use the tuned charge input; the GP always uses q_tilde (stationary range);
    the NN ensemble uses the charge input and settings from its own grid search."""
    return {
        "LightGBM ensemble": lambda: ColumnSurrogate(BootstrapEnsemble(lightgbm_factory(params[("lightgbm", target)]), args.members, args.seed), inputs),
        "HistGB ensemble": lambda: ColumnSurrogate(BootstrapEnsemble(histgb_factory(params[("histgb", target)]), args.members, args.seed), inputs),
        "Gaussian process": lambda: ColumnSurrogate(GaussianProcessSurrogate(args.gp_restarts, args.seed), INPUTS_SURFACE_CHARGE),
        "NN ensemble": lambda: ColumnSurrogate(
            NeuralEnsemble(args.nn_members, seed=args.seed, **{k: v for k, v in args.nn_config.items() if k != "charge_input"}),
            INPUTS_RAW_CHARGE if args.nn_config["charge_input"] == "Q_p" else INPUTS_SURFACE_CHARGE,
        ),
    }


def sweep_designs(df: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """For each sweep size: the best-eta_col test row and a median-eta_col test row."""
    rows = []
    for d_p in SWEEP_SIZES:
        sub = test[np.isclose(test[FEATURE_PARTICLE_DIAMETER], d_p)]
        if sub.empty:
            sub = df[np.isclose(df[FEATURE_PARTICLE_DIAMETER], d_p)]
        best = sub[TARGET_COLLECTION].idxmax()
        median = (sub[TARGET_COLLECTION] - sub[TARGET_COLLECTION].median()).abs().idxmin()
        rows += [(f"d_p={d_p:g} best", best), (f"d_p={d_p:g} median", median)]
    return pd.DataFrame(rows, columns=["design", "row"])


def run_sweeps(models, df, designs, bounds, out: Path) -> pd.DataFrame:
    """Predictions along +/-10% one-at-a-time sweeps; counts steps where a prediction is flat."""
    eps = np.linspace(-0.10, 0.10, 201)
    flat_rows = []
    for _, design in designs.iterrows():
        nominal = df.loc[[design["row"]], DESIGN_COLUMNS]
        fig, axes = plt.subplots(len(PERTURBED_FEATURES), len(TARGETS), figsize=(10, 9), squeeze=False)
        for i, feature in enumerate(PERTURBED_FEATURES):
            grid = nominal.loc[nominal.index.repeat(len(eps))].reset_index(drop=True)
            lo, hi = bounds[feature]
            grid[feature] = np.clip(nominal[feature].iloc[0] * (1 + eps), lo, hi)
            sync_charge(grid)
            for j, target in enumerate(TARGETS):
                ax = axes[i, j]
                for name, model in models[target].items():
                    mean, std = model.predict(grid)
                    line = ax.plot(100 * eps, mean, label=name)[0]
                    ax.fill_between(100 * eps, mean - std, mean + std, color=line.get_color(), alpha=0.15)
                    centre = len(eps) // 2
                    for level in LEVELS:
                        half = int(round(level / 0.10 * centre))
                        window = mean[centre - half : centre + half + 1]
                        flat_rows.append({
                            "design": design["design"], "feature": feature, "target": SHORT[target],
                            "surrogate": name, "level": level,
                            "range_in_window": float(window.max() - window.min()),
                            "flat_step_fraction": float(np.mean(np.abs(np.diff(window)) < 1e-9)),
                        })
                ax.set_xlabel(f"perturbation of {feature} (%)")
                ax.set_ylabel(SHORT[target])
                ax.grid(True, alpha=0.25)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"One-at-a-time sweeps, {design['design']} (band: +/-1 model std)")
        fig.tight_layout()
        save_figure(fig, out / "figures" / f"sweep_{design['design'].replace(' ', '_').replace('=', '')}.png", dpi=150)
    return pd.DataFrame(flat_rows)


def run_preview(models, test, bounds, args) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Model vs operating std under each perturbation level, plus a K-convergence check."""
    rng = np.random.default_rng(args.seed)
    rows = rng.choice(len(test), size=min(args.preview_designs, len(test)), replace=False)
    designs = test.iloc[rows][DESIGN_COLUMNS].reset_index(drop=True)
    summary, clip_rows = [], []
    for level in LEVELS:
        stacked, clipped = perturb(designs, level, args.draws, bounds, seed=args.seed + 1)
        clip_rows.append(clipped.assign(level=level))
        for target in TARGETS:
            for name, model in models[target].items():
                mean, std = model.predict(stacked)
                parts = variance_decomposition(mean, std, len(designs), args.draws)
                summary.append({
                    "level": level, "target": SHORT[target], "surrogate": name,
                    "median_model_std": float(parts["model_std"].median()),
                    "median_operating_std": float(parts["operating_std"].median()),
                    "p90_operating_std": float(parts["operating_std"].quantile(0.9)),
                    "operating_share_of_variance": float((parts["operating_std"] ** 2).sum() / (parts["total_std"] ** 2).sum()),
                    "flat_designs_fraction": float((parts["operating_std"] < 1e-6).mean()),
                })
    convergence = []
    for k in (8, 16, 32, 64, 128, 256):
        stacked, _ = perturb(designs, 0.10, k, bounds, seed=args.seed + 7)
        for target in TARGETS:
            for name, model in models[target].items():
                mean, std = model.predict(stacked)
                parts = variance_decomposition(mean, std, len(designs), k)
                convergence.append({"K": k, "target": SHORT[target], "surrogate": name,
                                    "median_operating_std": float(parts["operating_std"].median()),
                                    "mean_robust_mean": float(parts["mean"].mean())})
    return pd.DataFrame(summary), pd.concat(clip_rows, ignore_index=True), pd.DataFrame(convergence)


def plot_diagnostics(predictions: pd.DataFrame, retention: pd.DataFrame, binned: pd.DataFrame, per_dp: pd.DataFrame, out: Path) -> None:
    surrogates = list(predictions["surrogate"].unique())
    fig, axes = plt.subplots(len(TARGETS), len(surrogates), figsize=(4 * len(surrogates), 8), squeeze=False)
    for i, target in enumerate(TARGETS):
        for j, name in enumerate(surrogates):
            p = predictions[(predictions["target"] == SHORT[target]) & (predictions["surrogate"] == name)]
            ax = axes[i, j]
            sc = ax.scatter(p["y"], p["mean"], c=p["model_std"], s=8, cmap="viridis")
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_title(f"{name}, {SHORT[target]}", fontsize=9)
            ax.set_xlabel("COMSOL (held out)")
            ax.set_ylabel("predicted mean")
            fig.colorbar(sc, ax=ax, label="model std")
    fig.tight_layout()
    save_figure(fig, out / "figures" / "parity_test.png", dpi=150)

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(10, 4), squeeze=False)
    for j, target in enumerate(TARGETS):
        ax = axes[0, j]
        for name in surrogates:
            b = binned[(binned["target"] == SHORT[target]) & (binned["surrogate"] == name)]
            ax.plot(b["mean_std"], b["rmse"], marker="o", label=name)
        ax.axline((0, 0), slope=1, color="k", ls="--", lw=1, label="RMSE = std")
        ax.set_xlabel("mean model std in bin")
        ax.set_ylabel("RMSE in bin (held out)")
        ax.set_title(SHORT[target])
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "figures" / "binned_calibration.png", dpi=150)

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(10, 4), squeeze=False)
    for j, target in enumerate(TARGETS):
        ax = axes[0, j]
        for name in surrogates:
            r = retention[(retention["target"] == SHORT[target]) & (retention["surrogate"] == name)]
            line = ax.plot(r["kept_fraction"], r["rmse_by_std"], marker="o", label=f"{name} (drop by std)")[0]
            ax.plot(r["kept_fraction"], r["rmse_oracle"], ls=":", color=line.get_color())
        ax.set_xlabel("fraction of held-out points kept (lowest std first)")
        ax.set_ylabel("RMSE of kept points")
        ax.set_title(f"{SHORT[target]} (dotted: oracle)")
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "figures" / "error_retention.png", dpi=150)

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(10, 4), squeeze=False)
    for j, target in enumerate(TARGETS):
        ax = axes[0, j]
        for name in surrogates:
            s = per_dp[(per_dp["target"] == SHORT[target]) & (per_dp["surrogate"] == name)]
            line = ax.plot(s["d_p"], s["MAE"], marker="o", label=f"{name} MAE")[0]
            ax.plot(s["d_p"], s["mean_model_std"], ls="--", color=line.get_color())
        ax.set_xlabel("d_p (um)")
        ax.set_ylabel("held-out MAE (solid) / mean model std (dashed)")
        ax.set_title(SHORT[target])
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "figures" / "per_size_error.png", dpi=150)


def main() -> None:
    args = parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    df = load_true_data()
    save_dataframe(audit_dataset(df), out / "audit.csv")
    train_idx, test_idx = grouped_split(df, args.test_fraction, args.seed)
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    groups = group_labels(train)
    split = pd.DataFrame([
        {"set": "train", "rows": len(train), "operating_points": int(pd.Series(groups).nunique())},
        {"set": "test", "rows": len(test), "operating_points": int(group_labels(test).max() + 1)},
    ])
    save_dataframe(split, out / "split_summary.csv")
    log(f"data: {len(df)} rows, train {len(train)}, test {len(test)}")

    inputs, params, tuning = tune_inputs(train, groups, args)
    save_dataframe(tuning, out / "tuning.csv")
    log(f"tuning done; charge input = {tuning['chosen_input'].iloc[0]}")

    X_train, X_test = train[DESIGN_COLUMNS], test[DESIGN_COLUMNS]
    regions = region_labels(train, test, INPUTS_SURFACE_CHARGE)
    models, metric_rows, oof_rows, prediction_frames = {}, [], [], []
    retention_frames, binned_frames, per_dp_rows, region_rows = [], [], [], []
    for target in TARGETS:
        y_train, y_test = train[target].to_numpy(), test[target].to_numpy()
        models[target] = {}
        for name, build in surrogate_builders(params, target, inputs, args).items():
            n_jobs = 5 if name == "Gaussian process" else 1
            oof_mean, oof_std = out_of_fold(build, X_train, y_train, groups, n_jobs=n_jobs)
            calibration = calibrate(y_train, oof_mean, oof_std)
            model = build().fit(X_train, y_train)
            models[target][name] = model
            mean, std = model.predict(X_test)

            tag = {"target": SHORT[target], "surrogate": name}
            metric_rows.append({**tag, **point_metrics(y_test, mean), **uncertainty_metrics(y_test, mean, std, calibration),
                                "conformal_q": json.dumps(calibration.conformal)})
            oof_rows.append({**tag, **point_metrics(y_train, oof_mean), "spearman_std_abs_err": uncertainty_metrics(y_train, oof_mean, oof_std, calibration)["spearman_std_abs_err"]})
            prediction_frames.append(pd.DataFrame({**tag, "row": test.index, "d_p": test[FEATURE_PARTICLE_DIAMETER].to_numpy(),
                                                   "y": y_test, "mean": mean, "model_std": std,
                                                   "total_std": calibration.total_std(std)}).join(regions.reset_index(drop=True)))
            retention_frames.append(retention_curve(y_test, mean, std).assign(**tag))
            binned_frames.append(binned_calibration(y_test, mean, std).assign(**tag))
            abs_err = np.abs(y_test - mean)
            for d_p, idx in pd.Series(np.arange(len(test))).groupby(test[FEATURE_PARTICLE_DIAMETER].to_numpy()):
                idx = idx.to_numpy()
                per_dp_rows.append({**tag, "d_p": d_p, "n": len(idx), **point_metrics(y_test[idx], mean[idx]),
                                    "mean_model_std": float(std[idx].mean())})
            for column in ("edge", "distance_tercile"):
                for value, idx in pd.Series(np.arange(len(test))).groupby(regions[column].to_numpy()):
                    region_rows.append({**tag, "split_by": column, "value": str(value), "n": len(idx),
                                        "MAE": float(abs_err[idx].mean()), "mean_model_std": float(std[idx].mean())})
            log(f"{SHORT[target]} / {name}: test MAE {metric_rows[-1]['MAE']:.4f}, spearman {metric_rows[-1]['spearman_std_abs_err']:.3f}")

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    retention = pd.concat(retention_frames, ignore_index=True)
    binned = pd.concat(binned_frames, ignore_index=True)
    per_dp = pd.DataFrame(per_dp_rows)
    save_dataframe(metrics, out / "test_metrics.csv")
    save_dataframe(pd.DataFrame(oof_rows), out / "oof_metrics.csv")
    save_dataframe(predictions, out / "test_predictions.csv")
    save_dataframe(retention, out / "error_retention.csv")
    save_dataframe(binned, out / "binned_calibration.csv")
    save_dataframe(per_dp, out / "per_size_metrics.csv")
    save_dataframe(pd.DataFrame(region_rows), out / "region_metrics.csv")
    plot_diagnostics(predictions, retention, binned, per_dp, out)

    bounds = design_bounds(df, DESIGN_COLUMNS)
    designs = sweep_designs(df, test)
    save_dataframe(designs.assign(**{c: df.loc[designs["row"], c].to_numpy() for c in [*inputs, TARGET_COLLECTION]}), out / "sweep_designs.csv")
    save_dataframe(run_sweeps(models, df, designs, bounds, out), out / "sweep_flatness.csv")
    log("sweeps done")

    preview, clipping, convergence = run_preview(models, test, bounds, args)
    save_dataframe(preview, out / "perturbation_preview.csv")
    save_dataframe(clipping, out / "perturbation_clipping.csv")
    save_dataframe(convergence, out / "perturbation_k_convergence.csv")
    log(f"done in {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
