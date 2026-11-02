import numpy as np
import pandas as pd

from clustering_optimization_framework.config import TARGET_COLLISION, TARGET_REBOUND
from clustering_optimization_framework.robust_optimization import (
    DECISION_VARIABLES,
    Method,
    RobustEvaluator,
    Surrogate,
    compromise_index,
    hypervolume,
    nominal_bounds,
    objectives,
    optimise,
)
from clustering_optimization_framework.uncertainty import (
    FEATURE_SURFACE_CHARGE,
    VarianceModel,
    fit_variance_model,
)
from clustering_optimization_framework.config import (
    FEATURE_CHARGE,
    FEATURE_COLLECTOR_DIAMETER,
    FEATURE_FLOW_VELOCITY,
    FEATURE_PARTICLE_DIAMETER,
    FEATURE_VOLTAGE,
)

BOUNDS = {
    FEATURE_COLLECTOR_DIAMETER: (1.0, 3.0),
    FEATURE_FLOW_VELOCITY: (0.05, 0.7),
    FEATURE_VOLTAGE: (500.0, 12000.0),
    FEATURE_SURFACE_CHARGE: (0.8, 3.5),
    FEATURE_PARTICLE_DIAMETER: (0.5, 10.0),
    FEATURE_CHARGE: (1e-17, 4e-14),
}


class Toy:
    """Smooth stand-in surrogate: eta_c rises with V and charge, R_f rises with v_f."""

    def __init__(self, target):
        self.target = target

    def predict(self, X: pd.DataFrame):
        v = X[FEATURE_VOLTAGE].to_numpy() / 12000
        q = X[FEATURE_SURFACE_CHARGE].to_numpy() / 3.5
        u = X[FEATURE_FLOW_VELOCITY].to_numpy() / 0.7
        mean = 0.5 * v + 0.4 * q if self.target == TARGET_COLLISION else 0.1 + 0.8 * u**2
        return np.clip(mean, 0, 1), 0.01 + 0.02 * u


SURROGATES = {t: Surrogate(Toy(t), VarianceModel(2.0, 0.01)) for t in (TARGET_COLLISION, TARGET_REBOUND)}
X = np.array([[2.0, 0.3, 6000.0, 2.0], [2.0, 0.6, 11000.0, 3.0]])


def test_no_drift_has_no_operating_std():
    stats = RobustEvaluator(SURROGATES, 4.0, BOUNDS, level=0.0).evaluate(X)
    assert np.allclose(stats["eta_c_operating_std"], 0)
    assert np.allclose(stats["eta_c_mean"], stats["eta_c_nominal"])
    assert np.allclose(stats["eta_c_model_std"], 2.0 * (0.01 + 0.02 * X[:, 1] / 0.7))


def test_drift_adds_operating_std_and_totals_add_up():
    stats = RobustEvaluator(SURROGATES, 4.0, BOUNDS, level=0.10, n_draws=128).evaluate(X)
    assert (stats["eta_c_operating_std"] > 0).all()
    assert np.allclose(stats["R_f_total_std"] ** 2, stats["R_f_model_std"] ** 2 + stats["R_f_operating_std"] ** 2)


def test_objectives_penalise_by_lambda():
    stats = RobustEvaluator(SURROGATES, 4.0, BOUNDS, level=0.0).evaluate(X)
    a = objectives(stats, Method("A", False))
    b = objectives(stats, Method("B", True, 0.0, 2.0))
    assert np.allclose(a[:, 0], -stats["eta_c_nominal"])
    assert np.allclose(b[:, 0] - a[:, 0], 2.0 * stats["eta_c_model_std_nominal"])
    assert np.allclose(b[:, 1] - a[:, 1], 2.0 * stats["R_f_model_std_nominal"])


def test_nominal_bounds_keep_drift_inside_data():
    shrunk = nominal_bounds(BOUNDS, 0.10)
    lo, hi = shrunk[FEATURE_VOLTAGE]
    assert np.isclose(lo * 0.9, 500.0) and np.isclose(hi * 1.1, 12000.0)
    assert shrunk[FEATURE_SURFACE_CHARGE] == BOUNDS[FEATURE_SURFACE_CHARGE]


def test_robust_front_respects_shrunk_bounds():
    front = optimise(SURROGATES, 4.0, BOUNDS, Method("C", True, 0.10), n_draws=8, pop_size=20, n_gen=5)
    hi = nominal_bounds(BOUNDS, 0.10)[FEATURE_VOLTAGE][1]
    assert (front[FEATURE_VOLTAGE] <= hi + 1e-9).all()
    assert list(front.columns[:4]) == DECISION_VARIABLES


def test_variance_model_recovers_scale_and_noise():
    rng = np.random.default_rng(0)
    std = rng.uniform(0.005, 0.05, 20000)
    y = np.sqrt((2.0 * std) ** 2 + 0.01**2) * rng.standard_normal(20000)
    model = fit_variance_model(y, np.zeros_like(y), std)
    assert abs(model.scale - 2.0) < 0.1 and abs(model.noise_std - 0.01) < 0.002


def test_compromise_and_hypervolume():
    eta = np.array([0.5, 0.8, 0.9])
    rf = np.array([0.1, 0.2, 0.6])
    assert compromise_index(eta, rf) == 1
    assert np.isclose(hypervolume([0.5], [0.5]), 0.25)
