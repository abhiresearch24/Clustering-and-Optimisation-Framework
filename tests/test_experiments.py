import json

import numpy as np
import pandas as pd

from clustering_optimization_framework.benchmark import benchmark_surrogates
from clustering_optimization_framework.clustering import (
    cluster_stability,
    evaluate_cluster_counts,
    fit_kmeans_constraints,
)
from clustering_optimization_framework.config import (
    FEATURE_CHARGE,
    FEATURE_PARTICLE_COUNT,
    FEATURE_PARTICLE_DIAMETER,
    FEATURE_VOLTAGE,
    TARGET_COLLISION,
)
from clustering_optimization_framework.experiments import (
    compare_per_level,
    default_strategies,
    optimize_per_level,
    per_level_cluster_spaces,
    run_ablation,
)
from clustering_optimization_framework.modeling import split_features_target
from clustering_optimization_framework.pipeline import (
    create_surrogate_dataset,
    make_clustering_features,
    run_pipeline,
    select_best_cluster,
)
from synthetic import add_responses, make_grid, make_training_set, max_charge, particle_count


def test_ablation_scores_every_strategy_with_shared_normalisation(grid_df, training_df, bundles):
    surrogate = create_surrogate_dataset(grid_df, list(bundles.values()))
    cluster_result = fit_kmeans_constraints(make_clustering_features(surrogate), n_clusters=3)
    best = select_best_cluster(cluster_result.data, surrogate)
    cluster_rows = surrogate.loc[cluster_result.data.index[cluster_result.data["Cluster"] == best]]
    features = bundles[TARGET_COLLISION].feature_names

    result = run_ablation(
        default_strategies(surrogate, cluster_rows, features),
        bundles,
        cluster_result,
        best,
        training_features=split_features_target(training_df, TARGET_COLLISION)[0],
        seeds=range(2),
        pop_size=30,
        n_gen=8,
    )

    assert set(result.runs["strategy"]) == {
        "Full domain, no physics",
        "Full domain",
        "Cluster box (min-max)",
        "Cluster box (P10-P90, full d_p)",
        "Cluster membership",
    }
    assert result.runs["hypervolume"].between(0, 1.1**2).all()
    assert len(result.convergence) == 5 * 2 * 8
    assert "hv_at_gen_5_mean" in result.summary
    constrained = result.runs[result.runs["strategy"] != "Full domain, no physics"]
    assert (constrained["physics_violation_rate"] == 0).all()
    assert {"strategy", "metric", "p_value"} <= set(result.tests.columns)


def _strategy_spaces(surrogate, region, features):
    strategies = {s.name: s for s in default_strategies(surrogate, region, features)}
    return (
        strategies["Cluster box (min-max)"].design_space,
        strategies["Cluster box (P10-P90, full d_p)"].design_space,
    )


def test_percentile_box_tightens_inputs_but_keeps_full_particle_size(grid_df, bundles):
    surrogate = create_surrogate_dataset(grid_df, list(bundles.values()))
    features = bundles[TARGET_COLLISION].feature_names
    # A skewed region, like a real cluster: low-voltage rows dominate.
    low_voltage = surrogate[surrogate[FEATURE_VOLTAGE] <= 2000]
    full, tight = _strategy_spaces(surrogate, pd.concat([surrogate, *[low_voltage] * 10]), features)
    names = tight.variable_names
    voltage, dp = names.index(FEATURE_VOLTAGE), names.index(FEATURE_PARTICLE_DIAMETER)

    assert (tight.lower_bounds >= full.lower_bounds).all()
    assert (tight.upper_bounds <= full.upper_bounds).all()
    assert tight.upper_bounds[voltage] < full.upper_bounds[voltage]
    assert tight.lower_bounds[dp] == surrogate[FEATURE_PARTICLE_DIAMETER].min()
    assert tight.upper_bounds[dp] == surrogate[FEATURE_PARTICLE_DIAMETER].max()


def test_percentile_box_applies_charge_band_per_particle_size(grid_df, bundles):
    surrogate = create_surrogate_dataset(grid_df, list(bundles.values()))
    features = bundles[TARGET_COLLISION].feature_names
    low_charge = surrogate[
        surrogate[FEATURE_CHARGE] <= 0.3 * max_charge(surrogate[FEATURE_PARTICLE_DIAMETER])
    ]
    full, tight = _strategy_spaces(surrogate, pd.concat([surrogate, *[low_charge] * 10]), features)
    charge = tight.variable_names.index(FEATURE_CHARGE)

    # Q_p keeps its wide box; the P10-P90 band is enforced per d_p by the constraint.
    assert tight.upper_bounds[charge] == full.upper_bounds[charge]
    _, _, low_band, high_band = tight.conditional[FEATURE_CHARGE]
    _, _, low_full, high_full = full.conditional[FEATURE_CHARGE]
    assert (low_band >= low_full).all() and (high_band <= high_full).all()
    assert (high_band < high_full).all()


def test_benchmark_reports_mean_and_std_per_model(training_df):
    folds, summary = benchmark_surrogates(
        training_df.head(200), [TARGET_COLLISION], n_splits=3, n_repeats=1
    )

    assert {"r2_mean", "r2_std", "rmse_mean"} <= set(summary.columns)
    assert folds.groupby("model").size().eq(3).all()
    lightgbm = summary[summary["model"] == "LightGBM (tuned)"]
    assert lightgbm["r2_mean"].iloc[0] > 0.8


def test_cluster_diagnostics_are_well_formed(grid_df):
    features = add_responses(grid_df).drop(columns=[c for c in grid_df.columns if "Q_p/m_p" in c])

    scores = evaluate_cluster_counts(features, k_values=range(2, 5), sample_size=2000)
    stability = cluster_stability(features, n_clusters=3, seeds=range(3))

    assert list(scores["k"]) == [2, 3, 4]
    assert scores["silhouette"].between(-1, 1).all()
    assert len(stability) == 3
    assert stability["ari"].between(-1, 1).all()


def test_full_pipeline_smoke(tmp_path):
    candidate = tmp_path / "candidate.csv"
    training = tmp_path / "training.csv"
    make_grid(voltages=np.array([500, 6000, 12000])).to_csv(candidate, index=False)
    make_training_set(n=400).to_csv(training, index=False)
    output_dir = tmp_path / "out"

    run_pipeline(
        data_path=candidate,
        training_data_path=training,
        output_dir=output_dir,
        run_optimization=True,
        optimization_pop_size=30,
        optimization_generations=5,
        run_ablation=True,
        seeds=2,
        ablation_pop_size=20,
        ablation_generations=4,
        make_plots=True,
    )

    for name in [
        "run_config.json",
        "model_metrics.csv",
        "pareto_front.csv",
        "pareto_front.png",
        "ablation_summary.csv",
        "ablation_hv_convergence.png",
    ]:
        assert (output_dir / name).exists(), name
    bounds = next(output_dir.glob("cluster_*_optimization_bounds.json"))
    assert json.loads(bounds.read_text())["units"] == "physical"


def test_per_particle_size_optimisation_holds_size_fixed(grid_df, bundles):
    surrogate = create_surrogate_dataset(grid_df, list(bundles.values()))
    features = bundles[TARGET_COLLISION].feature_names
    space = default_strategies(surrogate, surrogate, features)[1].design_space
    sizes = [0.5, 3.0, 10.0]

    result = optimize_per_level(
        space, bundles, FEATURE_PARTICLE_DIAMETER, sizes, pop_size=20, n_gen=5
    )

    assert list(result.ranges[FEATURE_PARTICLE_DIAMETER]) == sizes
    assert len(result.best) == len(sizes)
    for size, group in result.fronts.groupby("level"):
        assert (group[FEATURE_PARTICLE_DIAMETER] == size).all()
        assert np.allclose(group[FEATURE_PARTICLE_COUNT], particle_count(size))
        assert group[FEATURE_CHARGE].between(0, max_charge(size) * (1 + 1e-9)).all()


def test_per_size_clustering_bounds_each_size_by_its_own_best_cluster(grid_df, bundles):
    surrogate = create_surrogate_dataset(grid_df, list(bundles.values()))
    features = bundles[TARGET_COLLISION].feature_names
    surrogate = surrogate[surrogate[FEATURE_PARTICLE_DIAMETER].isin([1.0, 5.0, 10.0])]

    cluster_spaces, full_spaces, chosen = per_level_cluster_spaces(
        surrogate, features, FEATURE_PARTICLE_DIAMETER
    )

    assert sorted(cluster_spaces) == [1.0, 5.0, 10.0]
    for size, space in cluster_spaces.items():
        full = full_spaces[size]
        assert space.fixed == {FEATURE_PARTICLE_DIAMETER: size}
        assert FEATURE_PARTICLE_DIAMETER not in space.variable_names
        assert (space.lower_bounds >= full.lower_bounds).all()
        assert (space.upper_bounds <= full.upper_bounds).all()
        charge = space.variable_names.index(FEATURE_CHARGE)
        assert full.upper_bounds[charge] <= max_charge(size) * (1 + 1e-9)
    assert (chosen["cluster_rows"] > 0).all()

    runs, summary = compare_per_level(
        {"cluster": cluster_spaces, "full": full_spaces},
        bundles,
        FEATURE_PARTICLE_DIAMETER,
        seeds=range(2),
        pop_size=20,
        n_gen=6,
    )
    assert len(runs) == 3 * 2 * 2
    assert runs["hypervolume"].between(0, 1.1**2).all()
    assert "best_collection_efficiency | cluster" in summary
