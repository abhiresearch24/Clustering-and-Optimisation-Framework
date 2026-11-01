"""Surrogate-model benchmarking and hyperparameter tuning under repeated cross-validation."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR

from .modeling import PARAMS_BY_TARGET, cross_validate_regressor, split_features_target

GPR_MAX_TRAIN = 1000


class SubsampledGPR(RegressorMixin, BaseEstimator):
    """Exact GPR fitted on at most *max_train* random training rows.

    Exact GPR with an ARD kernel costs O(n^3) per optimiser step, which is impractical for
    repeated CV on thousands of rows. The cap is reported in the model name.
    """

    def __init__(self, estimator=None, max_train: int = GPR_MAX_TRAIN, random_state: int = 82):
        self.estimator = estimator
        self.max_train = max_train
        self.random_state = random_state

    def fit(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        if len(x) > self.max_train:
            rows = np.random.default_rng(self.random_state).choice(
                len(x), self.max_train, replace=False
            )
            x, y = x[rows], y[rows]
        self.estimator_ = clone(self.estimator).fit(x, y)
        return self

    def predict(self, x):
        return self.estimator_.predict(np.asarray(x))


def baseline_estimators(target: str, n_features: int, random_state: int = 82) -> dict[str, object]:
    """Return the candidate surrogate models compared against the tuned LightGBM."""
    gpr_kernel = ConstantKernel() * RBF(length_scale=np.ones(n_features)) + WhiteKernel()
    return {
        "LightGBM (tuned)": lgb.LGBMRegressor(**PARAMS_BY_TARGET[target]),
        "Random forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=random_state
        ),
        "Extra trees": ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=random_state
        ),
        "Hist. gradient boosting": HistGradientBoostingRegressor(random_state=random_state),
        f"Gaussian process (<= {GPR_MAX_TRAIN} pts)": SubsampledGPR(
            GaussianProcessRegressor(
                kernel=gpr_kernel, normalize_y=True, random_state=random_state
            ),
            random_state=random_state,
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(64, 64),
            alpha=1e-3,
            max_iter=3000,
            early_stopping=True,
            random_state=random_state,
        ),
        "SVR (RBF)": SVR(C=1.0, epsilon=0.01),
        "k-NN": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "Polynomial ridge (deg 3)": make_pipeline(PolynomialFeatures(3), RidgeCV()),
    }


def benchmark_surrogates(
    data: pd.DataFrame,
    targets: list[str],
    n_splits: int = 5,
    n_repeats: int = 3,
    estimators: dict[str, object] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validate every candidate model for every target.

    Returns (per-fold scores, summary with mean and std per model and target).
    """
    fold_tables = []
    for target in targets:
        n_features = split_features_target(data, target)[0].shape[1]
        candidates = estimators or baseline_estimators(target, n_features)
        for name, estimator in candidates.items():
            scores = cross_validate_regressor(
                estimator, data, target, n_splits=n_splits, n_repeats=n_repeats
            )
            scores.insert(0, "model", name)
            scores.insert(0, "target", target)
            fold_tables.append(scores)
            print(f"  {target:>28} | {name:<26} R2={scores['r2'].mean():.4f}")

    folds = pd.concat(fold_tables, ignore_index=True)
    summary = (
        folds.groupby(["target", "model"])[["r2", "rmse", "mae"]]
        .agg(["mean", "std"])
        .sort_values(("rmse", "mean"))
        .sort_index(level="target", sort_remaining=False)
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return folds, summary.reset_index()


def tune_lightgbm(
    data: pd.DataFrame,
    target: str,
    n_trials: int = 100,
    n_splits: int = 5,
    random_state: int = 82,
) -> tuple[dict, pd.DataFrame]:
    """Bayesian (TPE) search of LightGBM hyperparameters, minimising repeated-CV RMSE.

    Returns (best parameters, trial history). Reported scores are CV scores, never test scores,
    so the held-out split in modeling.py stays untouched by tuning.
    """
    import optuna

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": random_state,
            "verbosity": -1,
        }
        scores = cross_validate_regressor(
            lgb.LGBMRegressor(**params), data, target, n_splits=n_splits, n_repeats=1
        )
        return float(scores["rmse"].mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    study.optimize(objective, n_trials=n_trials)

    best = {**study.best_params, "subsample_freq": 1, "random_state": random_state, "verbosity": -1}
    return best, study.trials_dataframe()
