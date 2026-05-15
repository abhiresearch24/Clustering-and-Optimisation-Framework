"""End-to-end workflow used by main.py."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .clustering import fit_kmeans_constraints, flatten_constraint_ranges
from .config import (
    DEFAULT_TARGET_COLUMNS,
    OUTPUT_DIR,
    RAW_DATA_DIR,
    TARGET_COLLECTION,
    TARGET_COLLISION,
    TARGET_REBOUND,
)
from .data import load_csv_dataset, load_excel_dataset, save_dataframe
from .modeling import (
    ModelBundle,
    predict_with_model_bundle,
    train_collection_model,
    train_collision_model,
    train_rebound_model,
)
from .optimization import run_nsga2_optimization
from .visualization import plot_pareto_front, save_figure


def main() -> None:
    """Parse CLI arguments and run the project workflow."""
    args = parse_args()
    run_pipeline(
        data_path=args.data,
        training_data_path=args.training_data,
        output_dir=args.output_dir,
        n_clusters=args.clusters,
        cluster=args.cluster,
        make_plots=args.plots,
        export_bounds=args.export_bounds,
        run_optimization=args.run_optimization,
        bounds_path=args.bounds,
        optimization_pop_size=args.optimization_pop_size,
        optimization_generations=args.optimization_generations,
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
        help="Optimization bounds JSON. If omitted, selected-cluster bounds are generated.",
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
    return parser.parse_args()


def run_pipeline(
    data_path: Path | None = None,
    training_data_path: Path | None = None,
    output_dir: Path = OUTPUT_DIR,
    n_clusters: int = 3,
    cluster: int | str = "best",
    make_plots: bool = False,
    export_bounds: bool = False,
    run_optimization: bool = False,
    bounds_path: Path | None = None,
    optimization_pop_size: int = 1000,
    optimization_generations: int = 200,
) -> None:
    """Run the complete project workflow."""
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = data_path or find_default_dataset(RAW_DATA_DIR)
    training_data_path = training_data_path or data_path

    print(f"Loading clustering dataset: {data_path}")
    df = load_dataset(data_path)

    print(f"Loading model-training dataset: {training_data_path}")
    training_df = load_dataset(training_data_path)

    print("Training available surrogate models...")
    model_bundles = train_available_models(training_df)
    save_model_metrics(model_bundles, output_dir / "model_metrics.csv")

    print("Creating surrogate dataset from trained model predictions...")
    surrogate_df = create_surrogate_dataset(df, model_bundles)
    save_dataframe(surrogate_df, output_dir / "surrogate_dataset.csv")

    print("Running KMeans clustering on surrogate dataset...")
    clustering_features = make_clustering_features(surrogate_df)
    cluster_result = fit_kmeans_constraints(clustering_features, n_clusters=n_clusters)
    selected_cluster = resolve_cluster_selection(cluster, cluster_result.data, surrogate_df)
    print(f"Selected cluster: {selected_cluster}")

    save_dataframe(cluster_result.data, output_dir / "clustered_data.csv")
    save_dataframe(cluster_result.scaled_data, output_dir / "clustered_data_scaled.csv")
    save_dataframe(cluster_result.constraint_ranges, output_dir / "constraint_ranges.csv")
    save_dataframe(cluster_result.constraint_ranges_scaled, output_dir / "constraint_ranges_scaled.csv")

    ranges = flatten_constraint_ranges(cluster_result.constraint_ranges, cluster=selected_cluster)
    ranges_scaled = flatten_constraint_ranges(
        cluster_result.constraint_ranges_scaled, cluster=selected_cluster
    )
    save_dataframe(ranges, output_dir / f"cluster_{selected_cluster}_ranges.csv")
    save_dataframe(ranges_scaled, output_dir / f"cluster_{selected_cluster}_ranges_scaled.csv")

    generated_bounds_path = output_dir / f"cluster_{selected_cluster}_optimization_bounds.json"
    if export_bounds or run_optimization:
        export_cluster_bounds_json(
            cluster_result.constraint_ranges_scaled,
            selected_cluster,
            generated_bounds_path,
        )
        print(f"Optimization bounds saved to: {generated_bounds_path}")

    if run_optimization:
        bounds_to_use = bounds_path or generated_bounds_path
        run_optimization_from_bounds(
            model_bundles=model_bundles,
            bounds_path=bounds_to_use,
            output_dir=output_dir,
            pop_size=optimization_pop_size,
            n_gen=optimization_generations,
        )

    if make_plots and {"Collision Efficiency(Maximised)", "Rebound(Minimised)"}.issubset(
        surrogate_df.columns
    ):
        fig = plot_pareto_front(surrogate_df)
        save_figure(fig, output_dir / "pareto_front.png")

    print("Pipeline complete.")
    print(f"Outputs saved to: {output_dir.resolve()}")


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
    """Load CSV or Excel data based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_csv_dataset(path)
    if suffix in {".xlsx", ".xls"}:
        return load_excel_dataset(path)
    raise ValueError(f"Unsupported data file type: {path.suffix}")


def train_available_models(df: pd.DataFrame) -> list[ModelBundle]:
    """Train only the models whose target columns exist in the dataset."""
    trainers = [
        (TARGET_COLLISION, train_collision_model),
        (TARGET_REBOUND, train_rebound_model),
        (TARGET_COLLECTION, train_collection_model),
    ]
    bundles = []

    for target, trainer in trainers:
        if target not in df.columns:
            print(f"Skipping {target}: target column not found.")
            continue
        bundle = trainer(df)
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


def create_surrogate_dataset(candidate_df: pd.DataFrame, model_bundles: list[ModelBundle]) -> pd.DataFrame:
    """Create a surrogate dataset by adding ML-predicted response columns."""
    surrogate_df = candidate_df.copy()

    for bundle in model_bundles:
        surrogate_df[bundle.target_name] = predict_with_model_bundle(bundle, surrogate_df)
        print(f"Predicted surrogate column: {bundle.target_name}")

    if not model_bundles:
        print("No trained models available. Using the input data as the surrogate dataset.")

    return surrogate_df


def export_cluster_bounds_json(
    constraint_ranges_scaled: pd.DataFrame,
    cluster: int,
    path: Path,
) -> Path:
    """Export selected cluster min/max bounds as JSON for optimization."""
    cluster_row = constraint_ranges_scaled[constraint_ranges_scaled["Cluster"] == cluster]
    if cluster_row.empty:
        raise ValueError(f"Cluster {cluster} was not found in constraint ranges.")

    row = cluster_row.iloc[0]
    feature_names = [
        column.removesuffix("_centroid")
        for column in constraint_ranges_scaled.columns
        if column.endswith("_centroid")
    ]
    lower_bounds = [float(row[f"{feature}_min"]) for feature in feature_names]
    upper_bounds = [float(row[f"{feature}_max"]) for feature in feature_names]

    payload = {
        "source": "selected_cluster_scaled_min_max",
        "cluster": int(cluster),
        "feature_names": feature_names,
        "lower_bounds": lower_bounds,
        "upper_bounds": upper_bounds,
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

    return payload


def run_optimization_from_bounds(
    model_bundles: list[ModelBundle],
    bounds_path: Path,
    output_dir: Path,
    pop_size: int,
    n_gen: int,
) -> None:
    """Run optimization using collision/rebound models and JSON bounds."""
    collision_bundle = find_model_bundle(model_bundles, TARGET_COLLISION)
    rebound_bundle = find_model_bundle(model_bundles, TARGET_REBOUND)

    if collision_bundle is None or rebound_bundle is None:
        raise ValueError(
            "Optimization requires trained collision and rebound models. "
            "Check that both target columns exist in the training data."
        )

    bounds = load_bounds_json(bounds_path)
    optimization_result = run_nsga2_optimization(
        collision_model=collision_bundle.model,
        rebound_model=rebound_bundle.model,
        lower_bounds=bounds["lower_bounds"],
        upper_bounds=bounds["upper_bounds"],
        feature_names=bounds["feature_names"],
        pop_size=pop_size,
        n_gen=n_gen,
    )

    save_dataframe(optimization_result.all_solutions, output_dir / "all_pareto_solutions.csv")
    save_dataframe(optimization_result.pareto_front, output_dir / "pareto_front.csv")
    print("Optimization complete.")


def find_model_bundle(model_bundles: list[ModelBundle], target: str) -> ModelBundle | None:
    """Find a trained model bundle by target column name."""
    for bundle in model_bundles:
        if bundle.target_name == target:
            return bundle
    return None


def make_clustering_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build numeric feature data for clustering."""
    drop_columns = [column for column in DEFAULT_TARGET_COLUMNS if column in df.columns]
    features = df.drop(columns=drop_columns)
    features = features.select_dtypes(include="number")

    if features.empty:
        raise ValueError("No numeric feature columns are available for clustering.")

    return features.dropna().reset_index(drop=True)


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
    aligned_source = source_df.loc[clustered_features.index].reset_index(drop=True)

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
