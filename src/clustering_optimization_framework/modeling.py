"""Model training and evaluation helpers."""

from dataclasses import dataclass
from typing import Iterable

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_TARGET_COLUMNS, TARGET_COLLECTION, TARGET_COLLISION, TARGET_REBOUND


@dataclass
class RegressionMetrics:
    """Train/test metrics for a regression model."""

    rmse_train: float
    rmse_test: float
    mae_train: float
    mae_test: float
    mse_train: float
    mse_test: float
    r2_train: float
    r2_test: float


@dataclass
class ModelBundle:
    """A trained model with its fitted scaler and feature metadata."""

    model: object
    scaler: StandardScaler
    feature_names: list[str]
    target_name: str
    metrics: RegressionMetrics


COLLISION_PARAMS = {
    "n_estimators": 189,
    "max_depth": 6,
    "learning_rate": 0.059525,
    "min_child_weight": 2,
    "num_leaves": 36,
    "subsample": 0.65974,
    "colsample_bytree": 0.7248,
    "reg_alpha": 0.310214,
    "reg_lambda": 0.52988,
    "min_child_samples": 30,
    "random_state": 82,
    "verbosity": -1,
}

REBOUND_PARAMS = {
    "n_estimators": 288,
    "max_depth": 12,
    "learning_rate": 0.0297246828,
    "min_child_weight": 2,
    "num_leaves": 37,
    "subsample": 0.553273161,
    "colsample_bytree": 0.858175,
    "reg_alpha": 0.10222422,
    "reg_lambda": 0.8043665353,
    "min_child_samples": 13,
    "random_state": 82,
    "verbosity": -1,
}

COLLECTION_PARAMS = {
    "n_estimators": 141,
    "max_depth": 8,
    "learning_rate": 0.0821892,
    "min_child_weight": 2,
    "num_leaves": 20,
    "subsample": 0.7548,
    "colsample_bytree": 0.73142,
    "reg_alpha": 0.29480,
    "reg_lambda": 0.33849,
    "min_child_samples": 14,
    "random_state": 82,
    "verbosity": -1,
}


def split_features_target(
    data: pd.DataFrame,
    target: str,
    drop_columns: Iterable[str] = DEFAULT_TARGET_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split feature columns and one target column."""
    ignored = [column for column in drop_columns if column in data.columns]
    features = data.drop(columns=ignored).select_dtypes(include="number")
    return features, data[target]


def evaluate_regressor(model, x_train, y_train, x_test, y_test) -> RegressionMetrics:
    """Calculate standard regression metrics."""
    preds_train = model.predict(x_train)
    preds_test = model.predict(x_test)

    return RegressionMetrics(
        rmse_train=float(np.sqrt(mean_squared_error(y_train, preds_train))),
        rmse_test=float(np.sqrt(mean_squared_error(y_test, preds_test))),
        mae_train=float(mean_absolute_error(y_train, preds_train)),
        mae_test=float(mean_absolute_error(y_test, preds_test)),
        mse_train=float(mean_squared_error(y_train, preds_train)),
        mse_test=float(mean_squared_error(y_test, preds_test)),
        r2_train=float(model.score(x_train, y_train)),
        r2_test=float(model.score(x_test, y_test)),
    )


def train_lightgbm_regressor(
    data: pd.DataFrame,
    target: str,
    params: dict,
    test_size: float = 0.2,
    random_state: int = 82,
) -> ModelBundle:
    """Train a LightGBM model using scaled numeric features."""
    x, y = split_features_target(data, target)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = lgb.LGBMRegressor(**params)
    model.fit(x_train_scaled, y_train)
    metrics = evaluate_regressor(model, x_train_scaled, y_train, x_test_scaled, y_test)

    return ModelBundle(
        model=model,
        scaler=scaler,
        feature_names=list(x.columns),
        target_name=target,
        metrics=metrics,
    )


def train_collision_model(data: pd.DataFrame) -> ModelBundle:
    """Train the collision-efficiency surrogate model."""
    return train_lightgbm_regressor(data, TARGET_COLLISION, COLLISION_PARAMS, test_size=0.3)


def train_rebound_model(data: pd.DataFrame) -> ModelBundle:
    """Train the rebound-probability surrogate model."""
    return train_lightgbm_regressor(data, TARGET_REBOUND, REBOUND_PARAMS, test_size=0.2)


def train_collection_model(data: pd.DataFrame) -> ModelBundle:
    """Train the collection-efficiency surrogate model."""
    return train_lightgbm_regressor(data, TARGET_COLLECTION, COLLECTION_PARAMS, test_size=0.2)


PARAMS_BY_TARGET = {
    TARGET_COLLISION: COLLISION_PARAMS,
    TARGET_REBOUND: REBOUND_PARAMS,
    TARGET_COLLECTION: COLLECTION_PARAMS,
}

TEST_SIZE_BY_TARGET = {
    TARGET_COLLISION: 0.3,
    TARGET_REBOUND: 0.2,
    TARGET_COLLECTION: 0.2,
}


def predict_with_model_bundle(bundle: ModelBundle, data: pd.DataFrame) -> pd.Series:
    """Predict a target for new candidate data using a trained model bundle."""
    missing_features = [column for column in bundle.feature_names if column not in data.columns]
    if missing_features:
        raise ValueError(
            f"Cannot predict {bundle.target_name}. Missing feature columns: {missing_features}"
        )

    features = data[bundle.feature_names]
    features_scaled = bundle.scaler.transform(features)
    predictions = bundle.model.predict(features_scaled)
    return pd.Series(predictions, index=data.index, name=bundle.target_name)


def predict_array(bundle: ModelBundle, x: np.ndarray, feature_names: Iterable[str]) -> np.ndarray:
    """Predict from a raw (physical-unit) array whose columns are named by *feature_names*.

    The bundle's own scaler is always applied, so callers never pass pre-scaled values.
    """
    frame = pd.DataFrame(np.atleast_2d(x), columns=list(feature_names))
    return predict_with_model_bundle(bundle, frame).to_numpy()


def cross_validate_regressor(
    estimator,
    data: pd.DataFrame,
    target: str,
    n_splits: int = 5,
    n_repeats: int = 3,
    random_state: int = 82,
) -> pd.DataFrame:
    """Repeated k-fold CV with the scaler fitted inside each fold. Returns one row per fold."""
    x, y = split_features_target(data, target)
    folds = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    rows = []

    for fold, (train_idx, test_idx) in enumerate(folds.split(x)):
        pipeline = make_pipeline(StandardScaler(), clone(estimator))
        pipeline.fit(x.iloc[train_idx], y.iloc[train_idx])
        y_true = y.iloc[test_idx]
        y_pred = pipeline.predict(x.iloc[test_idx])
        rows.append(
            {
                "fold": fold,
                "r2": float(r2_score(y_true, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                "mae": float(mean_absolute_error(y_true, y_pred)),
            }
        )

    return pd.DataFrame(rows)


def plot_actual_vs_predicted(model, x_train, y_train, x_test, y_test):
    """Create an actual-vs-predicted diagnostic plot."""
    datasets = [
        ("Training Set", y_train, model.predict(x_train), "dodgerblue"),
        ("Testing Set", y_test, model.predict(x_test), "mediumseagreen"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)

    for ax, (title, y_true, y_pred, color) in zip(axes, datasets):
        ax.scatter(y_true, y_pred, alpha=0.65, color=color)
        ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "k--", lw=1.5)
        ax.set_title(title)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")

    return fig
