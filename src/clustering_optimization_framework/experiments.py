"""Ablation study: does clustering-guided search beat optimising over the full domain?

Every strategy runs with the same surrogates, budget and seeds. Fronts are scored with one
shared normalisation so hypervolume and IGD+ are comparable across strategies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import mannwhitneyu
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .clustering import ClusterResult
from .config import (
    CONDITIONAL_BOUND_FEATURES,
    DEPENDENT_FEATURES,
    FULL_RANGE_FEATURES,
    TARGET_COLLECTION,
    TARGET_COLLISION,
    TARGET_REBOUND,
)
from .modeling import ModelBundle
from .optimization import (
    OBJECTIVE_LABELS,
    DesignSpace,
    build_design_space,
    fix_feature,
    run_nsga2_optimization,
)


@dataclass
class Strategy:
    """One optimisation setting compared in the ablation."""

    name: str
    design_space: DesignSpace
    enforce_physics: bool
    use_membership: bool


@dataclass
class AblationResult:
    """Per-run metrics, per-generation hypervolume and the final fronts of every run."""

    runs: pd.DataFrame
    convergence: pd.DataFrame
    summary: pd.DataFrame
    tests: pd.DataFrame
    fronts: pd.DataFrame


def default_strategies(
    candidate_df: pd.DataFrame,
    cluster_rows: pd.DataFrame,
    feature_names: Sequence[str],
    percentile_bounds: tuple[float, float] | None = (0.1, 0.9),
    full_range_features: Sequence[str] = FULL_RANGE_FEATURES,
) -> list[Strategy]:
    """The settings reported in the paper's ablation table.

    With *percentile_bounds*, a cluster box built from those quantiles of the cluster rows is
    added. *full_range_features* (d_p by default) keep their full dataset range in that box,
    and the charge limit is applied as a per-d_p percentile band.
    """
    full = build_design_space(
        candidate_df, feature_names, candidate_df, DEPENDENT_FEATURES, CONDITIONAL_BOUND_FEATURES
    )
    cluster_box = build_design_space(
        cluster_rows, feature_names, candidate_df, DEPENDENT_FEATURES, CONDITIONAL_BOUND_FEATURES
    )
    strategies = [
        Strategy("Full domain, no physics", full, enforce_physics=False, use_membership=False),
        Strategy("Full domain", full, enforce_physics=True, use_membership=False),
        Strategy("Cluster box (min-max)", cluster_box, enforce_physics=True, use_membership=False),
    ]
    if percentile_bounds is not None:
        low, high = percentile_bounds
        percentile_box = build_design_space(
            cluster_rows,
            feature_names,
            candidate_df,
            DEPENDENT_FEATURES,
            CONDITIONAL_BOUND_FEATURES,
            quantiles=percentile_bounds,
            full_range_features=full_range_features,
        )
        suffix = "".join(f", full {_short(name)}" for name in full_range_features)
        strategies.append(
            Strategy(
                f"Cluster box (P{low * 100:.0f}-P{high * 100:.0f}{suffix})",
                percentile_box,
                enforce_physics=True,
                use_membership=False,
            )
        )
    strategies.append(
        Strategy("Cluster membership", full, enforce_physics=True, use_membership=True)
    )
    return strategies


def run_ablation(
    strategies: Sequence[Strategy],
    bundles: Mapping[str, ModelBundle],
    cluster_result: ClusterResult,
    selected_cluster: int,
    training_features: pd.DataFrame,
    objectives: Sequence[tuple[str, str]] = ((TARGET_COLLISION, "max"), (TARGET_REBOUND, "min")),
    seeds: Sequence[int] = range(10),
    pop_size: int = 200,
    n_gen: int = 100,
) -> AblationResult:
    """Run every strategy for every seed and score the resulting Pareto fronts."""
    records = []
    support = _SupportDistance(training_features)

    for strategy in strategies:
        for seed in seeds:
            start = time.perf_counter()
            result = run_nsga2_optimization(
                design_space=strategy.design_space,
                bundles=bundles,
                objectives=objectives,
                enforce_physics=strategy.enforce_physics,
                membership=(cluster_result, selected_cluster) if strategy.use_membership else None,
                pop_size=pop_size,
                n_gen=n_gen,
                seed=seed,
            )
            elapsed = time.perf_counter() - start
            records.append((strategy, seed, result, elapsed))
            print(
                f"  {strategy.name:<26} seed={seed:<3} "
                f"pareto={len(result.pareto_front):<5} time={elapsed:.1f}s"
            )

    # Shared normalisation: ideal and nadir over every final front from every run.
    final_fronts = [_feasible_front(result) for _, _, result, _ in records]
    stacked = np.vstack([front for front in final_fronts if len(front)])
    ideal, nadir = stacked.min(axis=0), stacked.max(axis=0)
    scale = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
    reference_front = _non_dominated((stacked - ideal) / scale)
    hv = HV(ref_point=np.full(stacked.shape[1], 1.1))
    igd = IGDPlus(reference_front)

    run_rows, curve_rows, front_rows = [], [], []
    for (strategy, seed, result, elapsed), front in zip(records, final_fronts):
        normalized = (front - ideal) / scale if len(front) else front
        pareto = result.pareto_front
        distances = support.ratio(pareto) if len(pareto) else np.array([np.nan])
        violation = (
            pareto["Physics violation"] if "Physics violation" in pareto else pd.Series([0.0])
        )

        run_rows.append(
            {
                "strategy": strategy.name,
                "seed": seed,
                "hypervolume": float(hv(normalized)) if len(front) else 0.0,
                "igd_plus": float(igd(normalized)) if len(front) else np.nan,
                "n_pareto": len(pareto),
                "physics_violation_rate": float((violation > 1e-9).mean()),
                "median_support_ratio": float(np.nanmedian(distances)),
                "extrapolation_rate": float(np.nanmean(distances > 1.0)),
                "runtime_s": elapsed,
                **_engineering_metrics(pareto),
            }
        )

        for generation, gen_front in enumerate(result.history, start=1):
            value = float(hv((gen_front - ideal) / scale)) if len(gen_front) else 0.0
            curve_rows.append(
                {
                    "strategy": strategy.name,
                    "seed": seed,
                    "generation": generation,
                    "hypervolume": value,
                }
            )

        tagged = pareto[list(pareto.columns.difference(["Rank", "Feasible"]))].copy()
        tagged["strategy"], tagged["seed"] = strategy.name, seed
        tagged["support_ratio"] = distances if len(pareto) else []
        front_rows.append(tagged)

    runs = pd.DataFrame(run_rows)
    convergence = pd.DataFrame(curve_rows)
    return AblationResult(
        runs=runs,
        convergence=convergence,
        summary=summarize_runs(runs, convergence),
        tests=compare_strategies(runs, baseline="Full domain"),
        fronts=pd.concat(front_rows, ignore_index=True),
    )


def summarize_runs(runs: pd.DataFrame, convergence: pd.DataFrame) -> pd.DataFrame:
    """Mean and std per strategy, plus the generation at which 95% of final HV is reached."""
    metrics = [
        "hypervolume",
        "igd_plus",
        "n_pareto",
        "physics_violation_rate",
        "median_support_ratio",
        "extrapolation_rate",
        "best_collision_at_rebound_le_0.05",
        "lowest_rebound_at_collision_ge_0.95",
        "best_collection_efficiency",
        "runtime_s",
    ]
    summary = runs.groupby("strategy")[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    def generations_to_95(group: pd.DataFrame) -> float:
        final = group["hypervolume"].iloc[-1]
        reached = group[group["hypervolume"] >= 0.95 * final]
        return float(reached["generation"].iloc[0]) if final > 0 else np.nan

    speed = (
        convergence.groupby(["strategy", "seed"]).apply(generations_to_95, include_groups=False)
        .groupby("strategy")
        .agg(["mean", "std"])
    )
    summary["gen_to_95pct_hv_mean"] = speed["mean"]
    summary["gen_to_95pct_hv_std"] = speed["std"]

    # Hypervolume after a fixed number of generations: the equal-budget comparison.
    for generation in (5, 10, 20):
        at_budget = convergence[convergence["generation"] == generation]
        if len(at_budget):
            summary[f"hv_at_gen_{generation}_mean"] = at_budget.groupby("strategy")[
                "hypervolume"
            ].mean()
    return summary.reset_index()


def compare_strategies(runs: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Two-sided Mann-Whitney U test of each strategy against *baseline*, per metric."""
    rows = []
    reference = runs[runs["strategy"] == baseline]
    for strategy, group in runs.groupby("strategy"):
        if strategy == baseline:
            continue
        for metric in [
            "hypervolume",
            "igd_plus",
            "extrapolation_rate",
            "best_collision_at_rebound_le_0.05",
            "lowest_rebound_at_collision_ge_0.95",
            "best_collection_efficiency",
        ]:
            if metric not in group:
                continue
            a, b = group[metric].dropna(), reference[metric].dropna()
            identical = a.nunique() == 1 and b.nunique() == 1 and a.iloc[0] == b.iloc[0]
            if len(a) < 2 or len(b) < 2 or identical:
                p_value = np.nan
            else:
                p_value = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
            rows.append(
                {
                    "strategy": strategy,
                    "baseline": baseline,
                    "metric": metric,
                    "median": float(a.median()),
                    "baseline_median": float(b.median()),
                    "p_value": p_value,
                }
            )
    return pd.DataFrame(rows)


def _short(name: str) -> str:
    """'$\\mathbf{d_p}$' -> 'd_p' for strategy labels."""
    return name.replace(r"\mathbf", "").strip("${}")


def _engineering_metrics(pareto: pd.DataFrame) -> dict[str, float]:
    """Design-relevant points on the front, in the original response units."""
    collision = pareto.get(OBJECTIVE_LABELS[TARGET_COLLISION])
    rebound = pareto.get(OBJECTIVE_LABELS[TARGET_REBOUND])
    if collision is None or rebound is None or pareto.empty:
        return {}

    low_rebound = collision[rebound <= 0.05]
    high_collision = rebound[collision >= 0.95]
    metrics = {
        "best_collision_at_rebound_le_0.05": (
            float(low_rebound.max()) if len(low_rebound) else np.nan
        ),
        "lowest_rebound_at_collision_ge_0.95": (
            float(high_collision.min()) if len(high_collision) else np.nan
        ),
    }
    if TARGET_COLLECTION in pareto:
        metrics["best_collection_efficiency"] = float(pareto[TARGET_COLLECTION].max())
    return metrics


class _SupportDistance:
    """Distance from a design to its nearest training sample, relative to the training data.

    ratio = d_nn(x) / q95, where q95 is the 95th percentile of nearest-neighbour distances
    among the training samples themselves. ratio > 1 flags extrapolation, where the
    surrogate's predictions are least trustworthy.
    """

    def __init__(self, training_features: pd.DataFrame):
        self.columns = list(training_features.columns)
        self.scaler = StandardScaler().fit(training_features)
        scaled = self.scaler.transform(training_features)
        self.index = NearestNeighbors(n_neighbors=2).fit(scaled)
        nn_distances = self.index.kneighbors(scaled)[0][:, 1]
        self.q95 = float(np.quantile(nn_distances, 0.95)) or 1.0

    def ratio(self, designs: pd.DataFrame) -> np.ndarray:
        scaled = self.scaler.transform(designs[self.columns])
        return self.index.kneighbors(scaled, n_neighbors=1)[0][:, 0] / self.q95


def _feasible_front(result) -> np.ndarray:
    """Objective vectors (minimisation form) of the run's final feasible Pareto set."""
    population = result.raw_result.pop
    mask = (population.get("CV").ravel() <= 0) & (population.get("rank") == 0)
    return _non_dominated(population.get("F")[mask])


def _non_dominated(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    unique = np.unique(points, axis=0)
    return unique[NonDominatedSorting().do(unique, only_non_dominated_front=True)]


@dataclass
class PerLevelResult:
    """Optimised input ranges and best designs for each value of a fixed feature."""

    ranges: pd.DataFrame
    best: pd.DataFrame
    fronts: pd.DataFrame


def optimize_per_level(
    design_space: DesignSpace,
    bundles: Mapping[str, ModelBundle],
    feature: str,
    levels: Sequence[float],
    objectives: Sequence[tuple[str, str]] = ((TARGET_COLLISION, "max"), (TARGET_REBOUND, "min")),
    pop_size: int = 200,
    n_gen: int = 100,
    seed: int = 42,
) -> PerLevelResult:
    """Run one NSGA-II per level of *feature* (e.g. each particle size) with it held fixed.

    A conditional feature driven by *feature* (Q_p for d_p) gets its box narrowed to the band
    at that level, so the search starts inside the feasible region.
    """
    range_rows, best_rows, fronts = [], [], []

    for level in levels:
        space = fix_feature(design_space, feature, level)
        for dependent_name, (source, grid, low, high) in space.conditional.items():
            if source == feature and dependent_name in space.variable_names:
                index = space.variable_names.index(dependent_name)
                space.lower_bounds = space.lower_bounds.copy()
                space.upper_bounds = space.upper_bounds.copy()
                space.lower_bounds[index] = np.interp(level, grid, low)
                space.upper_bounds[index] = np.interp(level, grid, high)

        result = run_nsga2_optimization(
            design_space=space,
            bundles=bundles,
            objectives=objectives,
            pop_size=pop_size,
            n_gen=n_gen,
            seed=seed,
        )
        front = result.pareto_front
        print(f"  {_short(feature)}={level:<6} pareto={len(front)}")
        if front.empty:
            range_rows.append({feature: level, "n_pareto": 0})
            continue

        row = {feature: level, "n_pareto": len(front)}
        for column in [*space.variable_names, *space.dependent]:
            row[f"{column} min"] = float(front[column].min())
            row[f"{column} max"] = float(front[column].max())
        for target, _ in objectives:
            label = OBJECTIVE_LABELS.get(target, target)
            row[f"{label} min"] = float(front[label].min())
            row[f"{label} max"] = float(front[label].max())
        if TARGET_COLLECTION in front:
            row[f"{TARGET_COLLECTION} max"] = float(front[TARGET_COLLECTION].max())
        range_rows.append(row)

        ranking = (
            TARGET_COLLECTION if TARGET_COLLECTION in front else OBJECTIVE_LABELS[TARGET_COLLISION]
        )
        best = front.loc[front[ranking].idxmax()]
        best_rows.append(best.drop(["Rank", "Feasible"], errors="ignore"))
        fronts.append(front.assign(**{"level": level}))

    return PerLevelResult(
        ranges=pd.DataFrame(range_rows),
        best=pd.DataFrame(best_rows).reset_index(drop=True),
        fronts=pd.concat(fronts, ignore_index=True) if fronts else pd.DataFrame(),
    )


def size_design_space(
    rows: pd.DataFrame,
    feature_names: Sequence[str],
    level_feature: str,
    level: float,
    dependent: dict[str, tuple[str, np.ndarray, np.ndarray]],
    quantiles: tuple[float, float] = (0.0, 1.0),
) -> DesignSpace:
    """Box over the rows of one level (e.g. one particle size), with that level held fixed."""
    variables = [
        name for name in feature_names if name != level_feature and name not in dependent
    ]
    return DesignSpace(
        variable_names=variables,
        lower_bounds=rows[variables].quantile(quantiles[0]).to_numpy(dtype=float),
        upper_bounds=rows[variables].quantile(quantiles[1]).to_numpy(dtype=float),
        dependent=dict(dependent),
        fixed={level_feature: float(level)},
    )


def per_level_cluster_spaces(
    surrogate_df: pd.DataFrame,
    feature_names: Sequence[str],
    level_feature: str,
    n_clusters: int = 3,
    quantiles: tuple[float, float] = (0.1, 0.9),
) -> tuple[dict[float, DesignSpace], dict[float, DesignSpace], pd.DataFrame]:
    """Cluster each level separately and bound the search by its best cluster.

    Returns (cluster space per level, full space per level, summary of the chosen clusters).
    Inputs that are constant within a level (the level itself and features fixed by it) are
    left out of the clustering because they carry no information there.
    """
    from .clustering import fit_kmeans_constraints
    from .pipeline import make_clustering_features, select_best_cluster

    dependent = build_design_space(
        surrogate_df, feature_names, surrogate_df, DEPENDENT_FEATURES
    ).dependent
    constant = [level_feature, *dependent]
    cluster_spaces, full_spaces, rows = {}, {}, []

    for level, level_rows in surrogate_df.groupby(level_feature):
        features = make_clustering_features(level_rows).drop(columns=constant, errors="ignore")
        result = fit_kmeans_constraints(features, n_clusters=n_clusters)
        best = select_best_cluster(result.data, level_rows)
        best_rows = level_rows.loc[result.data.index[result.data["Cluster"] == best]]

        cluster_spaces[level] = size_design_space(
            best_rows, feature_names, level_feature, level, dependent, quantiles
        )
        full_spaces[level] = size_design_space(
            level_rows, feature_names, level_feature, level, dependent
        )

        summary = {level_feature: level, "best_cluster": best, "cluster_rows": len(best_rows)}
        space = cluster_spaces[level]
        for name, low, high in zip(space.variable_names, space.lower_bounds, space.upper_bounds):
            summary[f"{name} low"], summary[f"{name} high"] = low, high
        for target in [TARGET_COLLISION, TARGET_REBOUND, TARGET_COLLECTION]:
            if target in best_rows:
                summary[f"{target} cluster mean"] = float(best_rows[target].mean())
        rows.append(summary)

    return cluster_spaces, full_spaces, pd.DataFrame(rows)


def compare_per_level(
    spaces_by_strategy: Mapping[str, Mapping[float, DesignSpace]],
    bundles: Mapping[str, ModelBundle],
    level_feature: str,
    objectives: Sequence[tuple[str, str]] = ((TARGET_COLLISION, "max"), (TARGET_REBOUND, "min")),
    seeds: Sequence[int] = range(5),
    pop_size: int = 200,
    n_gen: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every strategy at every level for every seed.

    Hypervolume is normalised per level over all fronts at that level, so strategies are
    compared on equal terms within a particle size. Returns (per-run rows, per-level summary).
    """
    levels = sorted(next(iter(spaces_by_strategy.values())))
    run_rows = []

    for level in levels:
        records = []
        for strategy, spaces in spaces_by_strategy.items():
            for seed in seeds:
                result = run_nsga2_optimization(
                    design_space=spaces[level],
                    bundles=bundles,
                    objectives=objectives,
                    pop_size=pop_size,
                    n_gen=n_gen,
                    seed=seed,
                )
                records.append((strategy, seed, result))

        fronts = [_feasible_front(result) for _, _, result in records]
        stacked = np.vstack([front for front in fronts if len(front)])
        ideal, nadir = stacked.min(axis=0), stacked.max(axis=0)
        scale = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
        hv = HV(ref_point=np.full(stacked.shape[1], 1.1))

        for (strategy, seed, result), front in zip(records, fronts):
            curve = [
                float(hv((gen_front - ideal) / scale)) if len(gen_front) else 0.0
                for gen_front in result.history
            ]
            final = curve[-1] if curve else 0.0
            reached = [i for i, value in enumerate(curve, start=1) if value >= 0.95 * final]
            pareto = result.pareto_front
            run_rows.append(
                {
                    level_feature: level,
                    "strategy": strategy,
                    "seed": seed,
                    "hypervolume": float(hv((front - ideal) / scale)) if len(front) else 0.0,
                    "hv_at_gen_5": curve[4] if len(curve) > 4 else np.nan,
                    "hv_at_gen_10": curve[9] if len(curve) > 9 else np.nan,
                    "gen_to_95pct_hv": reached[0] if final > 0 else np.nan,
                    "best_collection_efficiency": (
                        float(pareto[TARGET_COLLECTION].max())
                        if TARGET_COLLECTION in pareto and len(pareto)
                        else np.nan
                    ),
                }
            )
        print(f"  {_short(level_feature)}={level:<6} done")

    runs = pd.DataFrame(run_rows)
    metrics = [
        "hypervolume",
        "hv_at_gen_5",
        "hv_at_gen_10",
        "gen_to_95pct_hv",
        "best_collection_efficiency",
    ]
    summary = runs.pivot_table(
        index=level_feature, columns="strategy", values=metrics, aggfunc="mean"
    )
    summary.columns = [f"{metric} | {strategy}" for metric, strategy in summary.columns]
    return runs, summary.reset_index()
