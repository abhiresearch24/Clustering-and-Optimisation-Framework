import numpy as np
import pandas as pd
import pytest

from clustering_optimization_framework.clustering import fit_kmeans_constraints, membership_margin
from clustering_optimization_framework.config import (
    CONDITIONAL_BOUND_FEATURES,
    DEPENDENT_FEATURES,
    FEATURE_CHARGE,
    FEATURE_PARTICLE_COUNT,
    FEATURE_PARTICLE_DIAMETER,
    TARGET_COLLISION,
    TARGET_REBOUND,
)
from clustering_optimization_framework.modeling import predict_array, predict_with_model_bundle
from clustering_optimization_framework.optimization import (
    _safe_min_max_scale,
    build_design_space,
    run_nsga2_optimization,
)
from clustering_optimization_framework.pipeline import (
    create_surrogate_dataset,
    export_design_space_json,
    load_design_space_json,
    make_clustering_features,
    select_best_cluster,
)
from synthetic import max_charge, particle_count


def test_safe_min_max_scale_handles_constant_values():
    scaled = _safe_min_max_scale(np.array([3.0, 3.0, 3.0]))

    assert np.array_equal(scaled, np.array([0.0, 0.0, 0.0]))


def test_predict_array_applies_the_bundles_own_scaler(bundles, training_df):
    bundle = bundles[TARGET_COLLISION]
    features = training_df[bundle.feature_names].head(20)

    expected = predict_with_model_bundle(bundle, features).to_numpy()
    actual = predict_array(bundle, features.to_numpy(), bundle.feature_names)

    np.testing.assert_allclose(actual, expected)


def _design_space(grid_df, feature_names, region=None):
    return build_design_space(
        grid_df if region is None else region,
        feature_names,
        reference=grid_df,
        dependent=DEPENDENT_FEATURES,
        conditional=CONDITIONAL_BOUND_FEATURES,
    )


def test_particle_count_is_derived_not_optimised(grid_df, bundles):
    space = _design_space(grid_df, bundles[TARGET_COLLISION].feature_names)

    assert FEATURE_PARTICLE_COUNT not in space.variable_names
    sizes = np.array([0.5, 2.0, 7.5])
    x = np.tile(space.lower_bounds, (3, 1))
    x[:, space.variable_names.index(FEATURE_PARTICLE_DIAMETER)] = sizes
    np.testing.assert_allclose(space.expand(x)[FEATURE_PARTICLE_COUNT], particle_count(sizes))


def test_charge_limit_depends_on_particle_size(grid_df, bundles):
    space = _design_space(grid_df, bundles[TARGET_COLLISION].feature_names)
    frame = pd.DataFrame(
        {
            FEATURE_PARTICLE_DIAMETER: [1.0, 1.0],
            FEATURE_CHARGE: [0.5 * max_charge(1.0), 3.0 * max_charge(1.0)],
        }
    )

    violation = space.conditional_violation(frame).max(axis=1)

    assert violation[0] <= 0
    assert violation[1] > 0


def test_optimisation_returns_feasible_physical_solutions(grid_df, bundles):
    feature_names = bundles[TARGET_COLLISION].feature_names
    space = _design_space(grid_df, feature_names)

    result = run_nsga2_optimization(
        space,
        bundles,
        objectives=[(TARGET_COLLISION, "max"), (TARGET_REBOUND, "min")],
        pop_size=40,
        n_gen=15,
        seed=1,
    )
    front = result.pareto_front

    assert len(front) > 0
    for name, low, high in zip(space.variable_names, space.lower_bounds, space.upper_bounds):
        assert front[name].between(low - 1e-9, high + 1e-9).all()
    assert (front["Physics violation"] <= 1e-9).all()
    np.testing.assert_allclose(
        front[FEATURE_PARTICLE_COUNT],
        np.interp(front[FEATURE_PARTICLE_DIAMETER], *_count_table(grid_df)),
    )
    assert len(result.history) == 15


def _count_table(grid_df):
    table = grid_df.groupby(FEATURE_PARTICLE_DIAMETER)[FEATURE_PARTICLE_COUNT].mean()
    return table.index.to_numpy(), table.to_numpy()


def test_membership_constraint_keeps_solutions_in_cluster(grid_df, bundles):
    surrogate = create_surrogate_dataset(grid_df, list(bundles.values()))
    cluster_result = fit_kmeans_constraints(make_clustering_features(surrogate), n_clusters=3)
    best = select_best_cluster(cluster_result.data, surrogate)
    space = _design_space(surrogate, bundles[TARGET_COLLISION].feature_names)

    result = run_nsga2_optimization(
        space,
        bundles,
        membership=(cluster_result, best),
        pop_size=40,
        n_gen=15,
        seed=2,
    )
    front = result.pareto_front
    full_rows = space.expand(front[space.variable_names].to_numpy())
    for target, bundle in bundles.items():
        full_rows[target] = predict_with_model_bundle(bundle, full_rows).to_numpy()

    assert len(front) > 0
    assert (membership_margin(cluster_result, full_rows, best) <= 1e-9).all()


def test_best_cluster_selection_stays_aligned_after_dropping_nan_rows():
    features = pd.DataFrame({"x": [0.0, 0.1, np.nan, 10.0, 10.1, 10.2]})
    source = features.assign(**{TARGET_COLLISION: [0.1, 0.1, 0.9, 0.9, 0.9, 0.9]})
    clustered = make_clustering_features(features).assign(Cluster=[0, 0, 1, 1, 1])

    assert select_best_cluster(clustered, source) == 1


def test_design_space_json_round_trip(tmp_path, grid_df, bundles):
    space = _design_space(grid_df, bundles[TARGET_COLLISION].feature_names)
    path = export_design_space_json(space, cluster=0, bounds_mode="box", path=tmp_path / "b.json")

    loaded = load_design_space_json(path)

    assert loaded.variable_names == space.variable_names
    np.testing.assert_allclose(loaded.lower_bounds, space.lower_bounds)
    x = np.vstack([space.lower_bounds, space.upper_bounds])
    pd.testing.assert_frame_equal(loaded.expand(x), space.expand(x))


def test_scaled_bounds_json_is_rejected(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(
        '{"units": "scaled", "feature_names": ["a"], "lower_bounds": [0], "upper_bounds": [1]}'
    )

    with pytest.raises(ValueError, match="physical units"):
        load_design_space_json(path)
