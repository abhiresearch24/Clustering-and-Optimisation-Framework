import numpy as np
import pandas as pd

from clustering_optimization_framework.config import (
    FEATURE_CHARGE,
    FEATURE_PARTICLE_DIAMETER,
    FEATURE_VOLTAGE,
    TARGET_COLLISION,
)
from clustering_optimization_framework.uncertainty import (
    DESIGN_COLUMNS,
    FEATURE_SURFACE_CHARGE,
    INPUTS_SURFACE_CHARGE,
    SURFACE_CHARGE_UNIT,
    BootstrapEnsemble,
    ColumnSurrogate,
    GaussianProcessSurrogate,
    NeuralEnsemble,
    add_surface_charge,
    audit_dataset,
    calibrate,
    design_bounds,
    group_labels,
    grouped_split,
    lightgbm_factory,
    perturb,
    uncertainty_metrics,
    variance_decomposition,
)


def test_surface_charge_follows_square_law(training_df):
    df = add_surface_charge(training_df)
    q = df[FEATURE_SURFACE_CHARGE] * SURFACE_CHARGE_UNIT * df[FEATURE_PARTICLE_DIAMETER] ** 2
    assert np.allclose(q, df[FEATURE_CHARGE], rtol=1e-9, atol=0)


def test_surface_charge_survives_min_max_scaling(training_df):
    from sklearn.preprocessing import MinMaxScaler

    df = add_surface_charge(training_df)
    scaled = MinMaxScaler().fit_transform(df[[FEATURE_SURFACE_CHARGE]])
    assert scaled.max() > 0.99


def test_audit_runs(training_df):
    audit = audit_dataset(add_surface_charge(training_df))
    assert audit.loc[audit["check"] == "missing values", "value"].item() == 0


def test_grouped_split_keeps_operating_points_together(training_df):
    df = add_surface_charge(training_df)
    train_idx, test_idx = grouped_split(df, 0.25, seed=1)
    labels = group_labels(df)
    assert not set(labels[train_idx]) & set(labels[test_idx])
    assert len(train_idx) + len(test_idx) == len(df)


def test_ensemble_predicts_bounded_mean_and_spread(training_df):
    df = add_surface_charge(training_df)
    params = {"n_estimators": 50, "num_leaves": 8, "subsample": 0.8}
    model = ColumnSurrogate(BootstrapEnsemble(lightgbm_factory(params), n_members=4, n_jobs=1), INPUTS_SURFACE_CHARGE)
    model.fit(df, df[TARGET_COLLISION].to_numpy())
    mean, std = model.predict(df.head(20))
    assert mean.shape == std.shape == (20,)
    assert np.all((mean >= 0) & (mean <= 1)) and np.all(std >= 0) and std.max() > 0


def test_gp_latent_std_shrinks_near_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (60, 2))
    y = 0.5 + 0.3 * np.sin(3 * X[:, 0]) + 0.01 * rng.standard_normal(60)
    gp = GaussianProcessSurrogate(n_restarts=0).fit(X, y)
    _, near = gp.predict(X[:5])
    _, far = gp.predict(np.full((1, 2), 5.0))
    assert near.max() < far[0]


def test_conformal_intervals_reach_nominal_coverage():
    rng = np.random.default_rng(0)
    std = rng.uniform(0.01, 0.05, 4000)
    y = 0.5 + 2.0 * std * rng.standard_normal(4000)  # model std underestimates the error by 2x
    mean = np.full_like(y, 0.5)
    calibration = calibrate(y[:2000], mean[:2000], std[:2000])
    metrics = uncertainty_metrics(y[2000:], mean[2000:], std[2000:], calibration)
    assert metrics["cov68_model_std"] < 0.5
    assert abs(metrics["cov90_conformal"] - 0.90) < 0.03


def test_perturbation_respects_bounds_and_charge_law(training_df):
    df = add_surface_charge(training_df)
    bounds = design_bounds(df, DESIGN_COLUMNS)
    designs = df[DESIGN_COLUMNS].head(5).reset_index(drop=True)
    stacked, clipped = perturb(designs, 0.10, 8, bounds, seed=0)
    assert len(stacked) == 40
    for name in (FEATURE_VOLTAGE, FEATURE_SURFACE_CHARGE):
        lo, hi = bounds[name]
        assert stacked[name].between(lo, hi).all()
    expected = stacked[FEATURE_SURFACE_CHARGE] * SURFACE_CHARGE_UNIT * stacked[FEATURE_PARTICLE_DIAMETER] ** 2
    assert np.allclose(stacked[FEATURE_CHARGE], expected, rtol=1e-9, atol=0)
    # Common random numbers: the relative change is the same for every unclipped design.
    ratio = (stacked[FEATURE_VOLTAGE].to_numpy() / designs[FEATURE_VOLTAGE].repeat(8).to_numpy()).reshape(5, 8)
    unclipped = (stacked[FEATURE_VOLTAGE].to_numpy().reshape(5, 8) < bounds[FEATURE_VOLTAGE][1]).all(axis=1) & (
        stacked[FEATURE_VOLTAGE].to_numpy().reshape(5, 8) > bounds[FEATURE_VOLTAGE][0]
    ).all(axis=1)
    if unclipped.sum() > 1:
        assert np.allclose(ratio[unclipped], ratio[unclipped][0])
    assert set(clipped.columns) >= {FEATURE_VOLTAGE}


def test_variance_decomposition_adds_up():
    rng = np.random.default_rng(0)
    mean = rng.uniform(0, 1, 3 * 10)
    std = rng.uniform(0, 0.1, 3 * 10)
    parts = variance_decomposition(mean, std, 3, 10)
    assert np.allclose(parts["total_std"] ** 2, parts["model_std"] ** 2 + parts["operating_std"] ** 2)
    flat = variance_decomposition(np.full(30, 0.4), std, 3, 10)
    assert np.allclose(flat["operating_std"], 0)
    assert isinstance(parts, pd.DataFrame)


def test_neural_ensemble_is_bounded_and_smooth():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 2, (200, 2))
    y = 0.2 + 0.5 * (X[:, 0] - 1)
    model = NeuralEnsemble(n_members=3, hidden=16, depth=2, epochs=30, log_inputs=True, n_jobs=1).fit(X, y)
    sweep = np.column_stack([np.linspace(1.4, 1.6, 50), np.full(50, 1.5)])
    mean, std = model.predict(sweep)
    assert np.all((mean >= 0) & (mean <= 1)) and std.max() > 0
    assert np.all(np.abs(np.diff(mean)) > 0)  # no flat steps between nearby inputs
