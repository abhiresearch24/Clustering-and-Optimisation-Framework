"""End-to-end workflow used by main.py."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .clustering import (
    cluster_stability,
    evaluate_cluster_counts,
    fit_kmeans_constraints,
    flatten_constraint_ranges,
)
from .config import (
    COLUMN_ALIASES,
    CONDITIONAL_BOUND_FEATURES,
    DEFAULT_TARGET_COLUMNS,
    DEPENDENT_FEATURES,
    FEATURE_PARTICLE_DIAMETER,
    FULL_RANGE_FEATURES,
    OUTPUT_DIR,
    RAW_DATA_DIR,
    RESPONSE_COLUMNS,
    TARGET_COLLECTION,
    TARGET_COLLISION,
    TARGET_REBOUND,
)
from .data import load_csv_dataset, load_excel_dataset, save_dataframe, standardize_columns
from .modeling import (
    PARAMS_BY_TARGET,
    TEST_SIZE_BY_TARGET,
    ModelBundle,
    predict_with_model_bundle,
    split_features_target,
    train_lightgbm_regressor,
)
from .optimization import DesignSpace, build_design_space, run_nsga2_optimization
from .visualization import (
    plot_cluster_diagnostics,
    plot_hypervolume_convergence,
    plot_pareto_front,
    plot_parity,
    plot_per_size_optimum,
    plot_strategy_fronts,
    save_figure,
)

OPTIMIZATION_OBJECTIVES = ((TARGET_COLLISION, "max"), (TARGET_REBOUND, "min"))


def main() -> None:
    """Parse CLI arguments and run the project workflow."""
    args = parse_args()
    run_pipeline(
        data_path=args.data,
        training_data_path=args.training_data,
        output_dir=args.output_dir,
        n_clusters=args.clusters,
        cluster=args.cluster,
        cluster_features=args.cluster_features,
        make_plots=args.plots,
        export_bounds=args.export_bounds,
        run_optimization=args.run_optimization,
        bounds_path=args.bounds,
        bounds_mode=args.bounds_mode,
        bound_quantiles=tuple(args.bound_quantiles),
        optimization_pop_size=args.optimization_pop_size,
        optimization_generations=args.optimization_generations,
        benchmark_models=args.benchmark_models,
        tune_trials=args.tune_trials,
        cluster_diagnostics=args.cluster_diagnostics,
        run_ablation=args.ablation,
        seeds=args.seeds,
        ablation_pop_size=args.ablation_pop_size,
        ablation_generations=args.ablation_generations,
        ablation_quantiles=tuple(args.ablation_quantiles),
        explain=args.shap,
        per_particle_size=args.per_particle_size,
        per_size_clustering=args.per_size_clustering,
        cli_args=vars(args),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run data loading, model training, clustering, and output generation."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Main dataset path. If omitted, the first CSV/XLSX file in data/raw is used.",
    )
    parser.add_argument(
        "--training-data",
        type=Path,
        default=None,
        help="Optional model-training dataset. Defaults to --data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where generated files are saved.",
    )
    parser.add_argument("--clusters", type=int, default=3, help="Number of KMeans clusters.")
    parser.add_argument(
        "--cluster",
        default="best",
        help="Cluster id used for range output, or 'best' to select automatically.",
    )
    parser.add_argument(
        "--cluster-features",
        choices=["inputs+responses", "inputs"],
        default="inputs+responses",
        help="Cluster on inputs and predicted responses (as in the paper) or on inputs only.",
    )
    parser.add_argument("--plots", action="store_true", help="Save available plots.")
    parser.add_argument(
        "--export-bounds",
        action="store_true",
        help="Export selected-cluster optimization bounds to JSON.",
    )
    parser.add_argument(
        "--run-optimization",
        action="store_true",
        help="Run NSGA-II optimization after model training and clustering.",
    )
    parser.add_argument(
        "--bounds",
        type=Path,
        default=None,
        help="Optimization bounds JSON (physical units). If omitted, cluster bounds are used.",
    )
    parser.add_argument(
        "--bounds-mode",
        choices=["box", "membership"],
        default="box",
        help="'box': selected-cluster min/max bounds. 'membership': full-domain bounds plus a "
        "constraint that every solution is assigned to the selected cluster.",
    )
    parser.add_argument(
        "--bound-quantiles",
        type=float,
        nargs=2,
        default=(0.0, 1.0),
        metavar=("LOW", "HIGH"),
        help="Quantiles of the cluster rows used as box bounds (0 1 = min-max, 0.1 0.9 = P10-P90). "
        "d_p always keeps its full range; Q_p uses the quantiles per d_p.",
    )
    parser.add_argument(
        "--optimization-pop-size",
        type=int,
        default=1000,
        help="NSGA-II population size.",
    )
    parser.add_argument(
        "--optimization-generations",
        type=int,
        default=200,
        help="Number of NSGA-II generations.",
    )
    parser.add_argument(
        "--benchmark-models",
        action="store_true",
        help="Compare LightGBM with baseline surrogates under repeated k-fold CV.",
    )
    parser.add_argument(
        "--tune-trials",
        type=int,
        default=0,
        help="If > 0, re-tune LightGBM with this many Optuna trials per target before training.",
    )
    parser.add_argument(
        "--cluster-diagnostics",
        action="store_true",
        help="Score k = 2..10 and measure cluster stability across seeds.",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Compare full-domain and clustering-guided optimisation over several seeds.",
    )
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds for the ablation.")
    parser.add_argument("--ablation-pop-size", type=int, default=200)
    parser.add_argument("--ablation-generations", type=int, default=100)
    parser.add_argument(
        "--ablation-quantiles",
        type=float,
        nargs=2,
        default=(0.1, 0.9),
        metavar=("LOW", "HIGH"),
        help="Quantiles for the percentile cluster-box strategy in the ablation.",
    )
    parser.add_argument("--shap", action="store_true", help="Save SHAP explanations of surrogates.")
    parser.add_argument(
        "--per-particle-size",
        action="store_true",
        help="Optimise separately at every particle size (cluster box and full domain) and save "
        "the optimised input ranges per size.",
    )
    parser.add_argument(
        "--per-size-clustering",
        action="store_true",
        help="Cluster each particle size separately, bound the search by its best cluster, and "
        "compare against full-space search at that size over --seeds seeds.",
    )
    return parser.parse_args()


def run_pipeline(
    data_path: Path | None = None,
    training_data_path: Path | None = None,
    output_dir: Path = OUTPUT_DIR,
    n_clusters: int = 3,
    cluster: int | str = "best",
    cluster_features: str = "inputs+responses",
    make_plots: bool = False,
    export_bounds: bool = False,
    run_optimization: bool = False,
    bounds_path: Path | None = None,
    bounds_mode: str = "box",
    bound_quantiles: tuple[float, float] = (0.0, 1.0),
    optimization_pop_size: int = 1000,
    optimization_generations: int = 200,
    benchmark_models: bool = False,
    tune_trials: int = 0,
    cluster_diagnostics: bool = False,
    run_ablation: bool = False,
    seeds: int = 10,
    ablation_pop_size: int = 200,
    ablation_generations: int = 100,
    ablation_quantiles: tuple[float, float] = (0.1, 0.9),
    explain: bool = False,
    per_particle_size: bool = False,
    per_size_clustering: bool = False,
    cli_args: dict | None = None,
) -> None:
    """Run the complete project workflow."""
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = data_path or find_default_dataset(RAW_DATA_DIR)
    training_data_path = training_data_path or data_path
    save_run_config(output_dir / "run_config.json", cli_args or {}, data_path, training_data_path)

    print(f"Loading clustering dataset: {data_path}")
    df = load_dataset(data_path)

    print(f"Loading model-training dataset: {training_data_path}")
    training_df = load_dataset(training_data_path)

    available_targets = [target for target in RESPONSE_COLUMNS if target in training_df.columns]

    if benchmark_models and available_targets:
        print("Benchmarking surrogate models with repeated 5-fold CV...")
        run_model_benchmark(training_df, available_targets, output_dir, make_plots)

    params_override = {}
    if tune_trials > 0:
        from .benchmark import tune_lightgbm

        for target in available_targets:
            print(f"Tuning LightGBM for {target} ({tune_trials} Optuna trials)...")
            params, trials = tune_lightgbm(training_df, target, n_trials=tune_trials)
            params_override[target] = params
            save_dataframe(trials, output_dir / f"tuning_trials_{_slug(target)}.csv")
        (output_dir / "tuned_params.json").write_text(
            json.dumps(params_override, indent=2), encoding="utf-8"
        )

    print("Training available surrogate models...")
    model_bundles = train_available_models(training_df, params_override)
    save_model_metrics(model_bundles, output_dir / "model_metrics.csv")

    if explain and model_bundles:
        print("Computing SHAP explanations...")
        run_shap_analysis(model_bundles, training_df, output_dir)

    print("Creating surrogate dataset from trained model predictions...")
    surrogate_df = create_surrogate_dataset(df, model_bundles)
    save_dataframe(surrogate_df, output_dir / "surrogate_dataset.csv")

    clustering_features = make_clustering_features(
        surrogate_df, include_responses=cluster_features == "inputs+responses"
    )

    if cluster_diagnostics:
        print("Scoring k = 2..10 and cluster stability...")
        run_cluster_diagnostics(clustering_features, n_clusters, output_dir, make_plots)

    print("Running KMeans clustering on surrogate dataset...")
    cluster_result = fit_kmeans_constraints(clustering_features, n_clusters=n_clusters)
    selected_cluster = resolve_cluster_selection(cluster, cluster_result.data, surrogate_df)
    print(f"Selected cluster: {selected_cluster}")

    save_dataframe(cluster_result.data, output_dir / "clustered_data.csv")
    save_dataframe(cluster_result.scaled_data, output_dir / "clustered_data_scaled.csv")
    save_dataframe(cluster_result.constraint_ranges, output_dir / "constraint_ranges.csv")
    save_dataframe(
        cluster_result.constraint_ranges_scaled, output_dir / "constraint_ranges_scaled.csv"
    )

    ranges = flatten_constraint_ranges(cluster_result.constraint_ranges, cluster=selected_cluster)
    ranges_scaled = flatten_constraint_ranges(
        cluster_result.constraint_ranges_scaled, cluster=selected_cluster
    )
    save_dataframe(ranges, output_dir / f"cluster_{selected_cluster}_ranges.csv")
    save_dataframe(ranges_scaled, output_dir / f"cluster_{selected_cluster}_ranges_scaled.csv")

    bundles = {bundle.target_name: bundle for bundle in model_bundles}
    model_features = model_bundles[0].feature_names if model_bundles else []
    labels = cluster_result.data["Cluster"]
    cluster_rows = surrogate_df.loc[labels.index[labels == selected_cluster]]

    generated_bounds_path = output_dir / f"cluster_{selected_cluster}_optimization_bounds.json"
    if (export_bounds or run_optimization) and model_features:
        design_space = build_design_space(
            cluster_rows if bounds_mode == "box" else surrogate_df,
            model_features,
            reference=surrogate_df,
            dependent=DEPENDENT_FEATURES,
            conditional=CONDITIONAL_BOUND_FEATURES,
            quantiles=bound_quantiles if bounds_mode == "box" else (0.0, 1.0),
            full_range_features=FULL_RANGE_FEATURES,
        )
        export_design_space_json(design_space, selected_cluster, bounds_mode, generated_bounds_path)
        print(f"Optimization bounds saved to: {generated_bounds_path}")

    if run_optimization:
        require_objective_models(bundles)
        bounds_to_use = bounds_path or generated_bounds_path
        design_space = load_design_space_json(bounds_to_use)
        membership = (cluster_result, selected_cluster) if bounds_mode == "membership" else None
        optimization_result = run_nsga2_optimization(
            design_space=design_space,
            bundles=bundles,
            objectives=OPTIMIZATION_OBJECTIVES,
            membership=membership,
            pop_size=optimization_pop_size,
            n_gen=optimization_generations,
        )
        save_dataframe(optimization_result.all_solutions, output_dir / "all_pareto_solutions.csv")
        save_dataframe(optimization_result.pareto_front, output_dir / "pareto_front.csv")
        print(f"Optimization complete: {len(optimization_result.pareto_front)} Pareto solutions.")

        if make_plots and len(optimization_result.pareto_front):
            fig = plot_pareto_front(optimization_result.pareto_front)
            save_figure(fig, output_dir / "pareto_front.png")

    if run_ablation:
        from .experiments import default_strategies
        from .experiments import run_ablation as run_ablation_study

        require_objective_models(bundles)
        print(f"Running ablation ({seeds} seeds per strategy)...")
        training_features, _ = split_features_target(training_df, available_targets[0])
        ablation = run_ablation_study(
            strategies=default_strategies(
                surrogate_df, cluster_rows, model_features, percentile_bounds=ablation_quantiles
            ),
            bundles=bundles,
            cluster_result=cluster_result,
            selected_cluster=selected_cluster,
            training_features=training_features,
            objectives=OPTIMIZATION_OBJECTIVES,
            seeds=range(seeds),
            pop_size=ablation_pop_size,
            n_gen=ablation_generations,
        )
        save_dataframe(ablation.runs, output_dir / "ablation_runs.csv")
        save_dataframe(ablation.summary, output_dir / "ablation_summary.csv")
        save_dataframe(ablation.tests, output_dir / "ablation_significance.csv")
        save_dataframe(ablation.convergence, output_dir / "ablation_convergence.csv")
        save_dataframe(ablation.fronts, output_dir / "ablation_fronts.csv")
        print(ablation.summary.to_string(index=False))

        if make_plots:
            save_figure(
                plot_hypervolume_convergence(ablation.convergence),
                output_dir / "ablation_hv_convergence.png",
            )
            save_figure(plot_strategy_fronts(ablation.fronts), output_dir / "ablation_fronts.png")

    if per_particle_size:
        require_objective_models(bundles)
        run_per_particle_size(
            surrogate_df,
            cluster_rows,
            model_features,
            bundles,
            bound_quantiles,
            output_dir,
            optimization_pop_size if run_optimization else ablation_pop_size,
            optimization_generations if run_optimization else ablation_generations,
            make_plots,
        )

    if per_size_clustering:
        from .experiments import compare_per_level, per_level_cluster_spaces

        require_objective_models(bundles)
        print("Clustering each particle size separately...")
        cluster_spaces, full_spaces, chosen = per_level_cluster_spaces(
            surrogate_df,
            model_features,
            FEATURE_PARTICLE_DIAMETER,
            n_clusters=n_clusters,
            quantiles=ablation_quantiles,
        )
        save_dataframe(chosen, output_dir / "per_size_cluster_bounds.csv")
        print(f"Comparing per-size cluster bounds with full space ({seeds} seeds per size)...")
        runs, summary = compare_per_level(
            {"Per-size cluster": cluster_spaces, "Full space": full_spaces},
            bundles,
            FEATURE_PARTICLE_DIAMETER,
            objectives=OPTIMIZATION_OBJECTIVES,
            seeds=range(seeds),
            pop_size=ablation_pop_size,
            n_gen=ablation_generations,
        )
        save_dataframe(runs, output_dir / "per_size_clustering_runs.csv")
        save_dataframe(summary, output_dir / "per_size_clustering_summary.csv")

    print("Pipeline complete.")
    print(f"Outputs saved to: {output_dir.resolve()}")


def run_per_particle_size(
    surrogate_df: pd.DataFrame,
    cluster_rows: pd.DataFrame,
    model_features: list[str],
    bundles: dict[str, ModelBundle],
    bound_quantiles: tuple[float, float],
    output_dir: Path,
    pop_size: int,
    n_gen: int,
    make_plots: bool,
) -> None:
    """Optimised input ranges at every particle size, for the cluster box and the full domain."""
    from .experiments import optimize_per_level

    sizes = np.sort(surrogate_df[FEATURE_PARTICLE_DIAMETER].unique())
    spaces = {
        "cluster": build_design_space(
            cluster_rows,
            model_features,
            reference=surrogate_df,
            dependent=DEPENDENT_FEATURES,
            conditional=CONDITIONAL_BOUND_FEATURES,
            quantiles=bound_quantiles,
            full_range_features=FULL_RANGE_FEATURES,
        ),
        "full_domain": build_design_space(
            surrogate_df,
            model_features,
            reference=surrogate_df,
            dependent=DEPENDENT_FEATURES,
            conditional=CONDITIONAL_BOUND_FEATURES,
        ),
    }

    best_by_space = {}
    for name, space in spaces.items():
        print(f"Optimising each particle size ({name})...")
        result = optimize_per_level(
            space,
            bundles,
            FEATURE_PARTICLE_DIAMETER,
            sizes,
            objectives=OPTIMIZATION_OBJECTIVES,
            pop_size=pop_size,
            n_gen=n_gen,
        )
        save_dataframe(result.ranges, output_dir / f"per_size_ranges_{name}.csv")
        save_dataframe(result.best, output_dir / f"per_size_best_{name}.csv")
        save_dataframe(result.fronts, output_dir / f"per_size_fronts_{name}.csv")
        best_by_space[name] = result.best.set_index(FEATURE_PARTICLE_DIAMETER)

    comparison = pd.DataFrame(
        {
            f"best {TARGET_COLLECTION} ({name})": best[TARGET_COLLECTION]
            for name, best in best_by_space.items()
        }
    )
    comparison["difference (cluster - full)"] = comparison.iloc[:, 0] - comparison.iloc[:, 1]
    save_dataframe(comparison.reset_index(), output_dir / "per_size_comparison.csv")
    print(comparison.round(4).to_string())

    if make_plots:
        save_figure(
            plot_per_size_optimum(best_by_space, FEATURE_PARTICLE_DIAMETER, TARGET_COLLECTION),
            output_dir / "per_size_best_collection.png",
        )


def find_default_dataset(raw_data_dir: Path) -> Path:
    """Return the first supported dataset from data/raw."""
    candidates = sorted(
        [
            *raw_data_dir.glob("*.csv"),
            *raw_data_dir.glob("*.xlsx"),
            *raw_data_dir.glob("*.xls"),
        ]
    )
    if not candidates:
        raise FileNotFoundError(
            "No dataset found. Put a CSV/XLSX file in data/raw or pass --data path/to/file."
        )
    return candidates[0]


def load_dataset(path: Path) -> pd.DataFrame:
    """Load CSV or Excel data based on file extension and normalise column names."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = load_csv_dataset(path)
    elif suffix in {".xlsx", ".xls"}:
        df = load_excel_dataset(path)
    else:
        raise ValueError(f"Unsupported data file type: {path.suffix}")
    return standardize_columns(df, COLUMN_ALIASES)


def train_available_models(
    df: pd.DataFrame, params_override: dict[str, dict] | None = None
) -> list[ModelBundle]:
    """Train only the models whose target columns exist in the dataset."""
    params_override = params_override or {}
    bundles = []

    for target in RESPONSE_COLUMNS:
        if target not in df.columns:
            print(f"Skipping {target}: target column not found.")
            continue
        bundle = train_lightgbm_regressor(
            df,
            target,
            params_override.get(target, PARAMS_BY_TARGET[target]),
            test_size=TEST_SIZE_BY_TARGET[target],
        )
        bundles.append(bundle)
        print(
            f"Trained {target}: "
            f"test RMSE={bundle.metrics.rmse_test:.4f}, "
            f"test R2={bundle.metrics.r2_test:.4f}"
        )

    if not bundles:
        print("No model targets found. Clustering outputs will still be generated.")

    return bundles


def save_model_metrics(model_bundles: list[ModelBundle], path: Path) -> None:
    """Save model metrics to CSV."""
    if not model_bundles:
        return

    metrics = []
    for bundle in model_bundles:
        row = {"target": bundle.target_name}
        row.update(asdict(bundle.metrics))
        metrics.append(row)

    save_dataframe(pd.DataFrame(metrics), path)


def run_model_benchmark(
    training_df: pd.DataFrame, targets: list[str], output_dir: Path, make_plots: bool
) -> None:
    """Save CV scores of every baseline surrogate, and out-of-fold parity plots for LightGBM."""
    import lightgbm as lgb

    from .benchmark import benchmark_surrogates

    folds, summary = benchmark_surrogates(training_df, targets)
    save_dataframe(folds, output_dir / "benchmark_cv_folds.csv")
    save_dataframe(summary, output_dir / "benchmark_cv_summary.csv")

    if not make_plots:
        return
    for target in targets:
        x, y = split_features_target(training_df, target)
        estimator = make_pipeline(StandardScaler(), lgb.LGBMRegressor(**PARAMS_BY_TARGET[target]))
        predictions = cross_val_predict(
            estimator, x, y, cv=KFold(5, shuffle=True, random_state=82)
        )
        save_figure(
            plot_parity(y.to_numpy(), predictions, f"LightGBM, out-of-fold: {target}"),
            output_dir / f"parity_oof_{_slug(target)}.png",
        )


def run_shap_analysis(
    model_bundles: list[ModelBundle], training_df: pd.DataFrame, output_dir: Path
) -> None:
    """Save SHAP importance tables and summary/dependence plots for each surrogate."""
    from .interpretation import (
        plot_shap_dependence,
        plot_shap_summary,
        shap_importance,
        shap_values_for_bundle,
    )

    tables = []
    for bundle in model_bundles:
        values, features = shap_values_for_bundle(bundle, training_df)
        importance = shap_importance(values, bundle.target_name)
        tables.append(importance)
        slug = _slug(bundle.target_name)
        save_figure(
            plot_shap_summary(values, features, f"SHAP: {bundle.target_name}"),
            output_dir / f"shap_summary_{slug}.png",
        )
        top_feature = importance["feature"].iloc[0]
        save_figure(
            plot_shap_dependence(values, features, top_feature, f"{bundle.target_name}"),
            output_dir / f"shap_dependence_{slug}.png",
        )
    save_dataframe(pd.concat(tables, ignore_index=True), output_dir / "shap_importance.csv")


def run_cluster_diagnostics(
    features: pd.DataFrame, n_clusters: int, output_dir: Path, make_plots: bool
) -> None:
    """Save k-selection scores and seed/bootstrap stability of the chosen k."""
    scores = evaluate_cluster_counts(features)
    save_dataframe(scores, output_dir / "cluster_k_selection.csv")
    stability = cluster_stability(features, n_clusters)
    save_dataframe(stability, output_dir / "cluster_stability_ari.csv")
    print(scores.to_string(index=False))
    print(f"Stability for k={n_clusters}: mean ARI={stability['ari'].mean():.3f}")
    if make_plots:
        save_figure(plot_cluster_diagnostics(scores), output_dir / "cluster_k_selection.png")


def create_surrogate_dataset(candidate_df: pd.DataFrame, model_bundles: list[ModelBundle]) -> pd.DataFrame:
    """Create a surrogate dataset by adding ML-predicted response columns."""
    surrogate_df = candidate_df.copy()

    for bundle in model_bundles:
        surrogate_df[bundle.target_name] = predict_with_model_bundle(bundle, surrogate_df)
        print(f"Predicted surrogate column: {bundle.target_name}")

    if not model_bundles:
        print("No trained models available. Using the input data as the surrogate dataset.")

    return surrogate_df


def export_design_space_json(
    design_space: DesignSpace,
    cluster: int,
    bounds_mode: str,
    path: Path,
) -> Path:
    """Export the optimisation design space (physical units) as JSON."""
    payload = {
        "source": f"selected_cluster_{bounds_mode}",
        "units": "physical",
        "cluster": int(cluster),
        "feature_names": design_space.variable_names,
        "lower_bounds": design_space.lower_bounds.tolist(),
        "upper_bounds": design_space.upper_bounds.tolist(),
        "dependent": {
            feature: {"source": source, "grid": grid.tolist(), "values": values.tolist()}
            for feature, (source, grid, values) in design_space.dependent.items()
        },
        "conditional": {
            feature: {
                "source": source,
                "grid": grid.tolist(),
                "lower": lower.tolist(),
                "upper": upper.tolist(),
            }
            for feature, (source, grid, lower, upper) in design_space.conditional.items()
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_bounds_json(path: Path) -> dict:
    """Load and validate an optimization bounds JSON file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"feature_names", "lower_bounds", "upper_bounds"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Bounds JSON is missing required keys: {sorted(missing)}")

    feature_names = payload["feature_names"]
    lower_bounds = payload["lower_bounds"]
    upper_bounds = payload["upper_bounds"]

    if not (len(feature_names) == len(lower_bounds) == len(upper_bounds)):
        raise ValueError("feature_names, lower_bounds, and upper_bounds must have equal length.")
    units = payload.get("units", "physical")
    if units != "physical" or "scaled" in payload.get("source", ""):
        raise ValueError("Bounds must be in physical units; scaled bounds are no longer supported.")

    return payload


def load_design_space_json(path: Path) -> DesignSpace:
    """Rebuild a DesignSpace from an exported (or hand-written) bounds JSON."""
    payload = load_bounds_json(path)
    return DesignSpace(
        variable_names=list(payload["feature_names"]),
        lower_bounds=np.asarray(payload["lower_bounds"], dtype=float),
        upper_bounds=np.asarray(payload["upper_bounds"], dtype=float),
        dependent={
            feature: (spec["source"], np.asarray(spec["grid"]), np.asarray(spec["values"]))
            for feature, spec in payload.get("dependent", {}).items()
        },
        conditional={
            feature: (
                spec["source"],
                np.asarray(spec["grid"]),
                np.asarray(spec["lower"]),
                np.asarray(spec["upper"]),
            )
            for feature, spec in payload.get("conditional", {}).items()
        },
    )


def require_objective_models(bundles: dict[str, ModelBundle]) -> None:
    """Optimisation needs the collision and rebound surrogates."""
    if TARGET_COLLISION not in bundles or TARGET_REBOUND not in bundles:
        raise ValueError(
            "Optimization requires trained collision and rebound models. "
            "Check that both target columns exist in the training data."
        )


def find_model_bundle(model_bundles: list[ModelBundle], target: str) -> ModelBundle | None:
    """Find a trained model bundle by target column name."""
    for bundle in model_bundles:
        if bundle.target_name == target:
            return bundle
    return None


def make_clustering_features(df: pd.DataFrame, include_responses: bool = True) -> pd.DataFrame:
    """Build numeric feature data for clustering.

    With *include_responses*, predicted responses are clustered together with the inputs, so
    clusters describe operating regimes (inputs and performance) rather than only grid cells.
    The original row index is kept so cluster labels stay aligned with *df*.
    """
    keep = RESPONSE_COLUMNS if include_responses else []
    drop_columns = [
        column for column in DEFAULT_TARGET_COLUMNS if column in df.columns and column not in keep
    ]
    features = df.drop(columns=drop_columns)
    features = features.select_dtypes(include="number")

    if features.empty:
        raise ValueError("No numeric feature columns are available for clustering.")

    return features.dropna()


def resolve_cluster_selection(cluster: int | str, clustered_features: pd.DataFrame, source_df: pd.DataFrame) -> int:
    """Resolve a numeric cluster id, including automatic best-cluster selection."""
    if isinstance(cluster, int):
        return cluster

    cluster_text = str(cluster).strip().lower()
    if cluster_text != "best":
        return int(cluster_text)

    return select_best_cluster(clustered_features, source_df)


def select_best_cluster(clustered_features: pd.DataFrame, source_df: pd.DataFrame) -> int:
    """Select the best cluster from available objective columns.

    Higher collection/collision efficiency is better. Lower rebound is better.
    If none of those columns are present, the largest cluster is selected.
    """
    scored = clustered_features[["Cluster"]].copy()
    aligned_source = source_df.loc[clustered_features.index]

    score_columns = []
    for column, direction in [
        (TARGET_COLLECTION, "max"),
        (TARGET_COLLISION, "max"),
        (TARGET_REBOUND, "min"),
    ]:
        if column not in aligned_source.columns:
            continue

        values = aligned_source[column]
        value_range = values.max() - values.min()
        if value_range == 0:
            normalized = values * 0
        else:
            normalized = (values - values.min()) / value_range

        score_column = f"{column}_score"
        scored[score_column] = normalized if direction == "max" else 1 - normalized
        score_columns.append(score_column)

    if not score_columns:
        return int(scored["Cluster"].value_counts().idxmax())

    scored["best_cluster_score"] = scored[score_columns].mean(axis=1)
    cluster_scores = scored.groupby("Cluster")["best_cluster_score"].mean()
    return int(cluster_scores.idxmax())


def save_run_config(path: Path, cli_args: dict, data_path: Path, training_data_path: Path) -> None:
    """Record arguments, data files and package versions so every output is reproducible."""
    packages = ["numpy", "pandas", "scikit-learn", "lightgbm", "pymoo", "optuna", "shap"]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None

    payload = {
        "arguments": {key: str(value) for key, value in cli_args.items()},
        "data": str(data_path),
        "training_data": str(training_data_path),
        "python": platform.python_version(),
        "packages": versions,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _slug(name: str) -> str:
    """File-name-safe version of a LaTeX column name."""
    cleaned = name.replace(r"\mathbf", "").replace("$", "")
    return "".join(character if character.isalnum() else "_" for character in cleaned).strip("_")
