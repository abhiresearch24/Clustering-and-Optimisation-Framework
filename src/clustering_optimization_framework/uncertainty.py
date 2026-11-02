"""Surrogates with predictive uncertainty for the dual-uncertainty robust optimisation study.

Milestone 1: audit the COMSOL data, fit surrogate ensembles for eta_c and R_f, and test on
held-out operating points whether their spread says anything about their actual errors.

Charge follows the square-diameter law Q_p = q_tilde * d_p**2 in the data, with the same
q_tilde range at every particle size. q_tilde is used as the charge input, so every size
shares one design box and perturbing Q_p at fixed d_p is the same as perturbing q_tilde.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from scipy.stats import loguniform, norm, randint, spearmanr, uniform
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config import (
    CHARGE_TO_MASS,
    COLUMN_ALIASES,
    FEATURE_CHARGE,
    FEATURE_COLLECTOR_DIAMETER,
    FEATURE_FLOW_VELOCITY,
    FEATURE_PARTICLE_COUNT,
    FEATURE_PARTICLE_DIAMETER,
    FEATURE_VOLTAGE,
    RAW_DATA_DIR,
    TARGET_COLLECTION,
    TARGET_COLLISION,
    TARGET_REBOUND,
)
from .data import load_csv_dataset, standardize_columns

FEATURE_SURFACE_CHARGE = r"$\mathbf{\tilde{q}}$"  # Q_p / d_p**2, in SURFACE_CHARGE_UNIT
# q_tilde in C/um^2 is ~1e-16, below the range that MinMaxScaler treats as constant.
SURFACE_CHARGE_UNIT = 1e-16

INPUTS_SURFACE_CHARGE = [
    FEATURE_COLLECTOR_DIAMETER,
    FEATURE_FLOW_VELOCITY,
    FEATURE_VOLTAGE,
    FEATURE_SURFACE_CHARGE,
    FEATURE_PARTICLE_DIAMETER,
]
INPUTS_RAW_CHARGE = [
    FEATURE_COLLECTOR_DIAMETER,
    FEATURE_FLOW_VELOCITY,
    FEATURE_VOLTAGE,
    FEATURE_CHARGE,
    FEATURE_PARTICLE_DIAMETER,
]
# Columns a design carries, so that either charge input can be fed to a surrogate.
DESIGN_COLUMNS = [*INPUTS_SURFACE_CHARGE, FEATURE_CHARGE]
TARGETS = [TARGET_COLLISION, TARGET_REBOUND]

# Rows sharing an operating point (D, v_f, V) are held out together.
GROUP_COLUMNS = [FEATURE_COLLECTOR_DIAMETER, FEATURE_FLOW_VELOCITY, FEATURE_VOLTAGE]

# Uncertain operating inputs; D and d_p stay fixed during robustness evaluation.
PERTURBED_FEATURES = [FEATURE_VOLTAGE, FEATURE_FLOW_VELOCITY, FEATURE_SURFACE_CHARGE]

DEFAULT_TRUE_DATA = RAW_DATA_DIR / "unsupervised_learning_true_data_1.csv"
COVERAGE_LEVELS = (0.68, 0.90, 0.95)

# Best NN setting of the grouped-CV grid search on the milestone-1 training set
# (outputs/robust/nn_grid*.csv).
DEFAULT_NN_CONFIG = {
    "charge_input": "q_tilde",
    "log_inputs": True,
    "hidden": 256,
    "depth": 5,
    "epochs": 250,
    "weight_decay": 1e-4,
}


# ---------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------


def add_surface_charge(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with q_tilde = Q_p / d_p**2 (units of 1e-16 C/um^2)."""
    out = df.copy()
    out[FEATURE_SURFACE_CHARGE] = (
        out[FEATURE_CHARGE] / out[FEATURE_PARTICLE_DIAMETER] ** 2 / SURFACE_CHARGE_UNIT
    )
    return out


def sync_charge(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute Q_p = q_tilde * d_p**2 in place after q_tilde has been changed."""
    df[FEATURE_CHARGE] = (
        df[FEATURE_SURFACE_CHARGE] * SURFACE_CHARGE_UNIT * df[FEATURE_PARTICLE_DIAMETER] ** 2
    )
    return df


def load_true_data(path: str | Path = DEFAULT_TRUE_DATA) -> pd.DataFrame:
    """Load the COMSOL-labelled dataset with canonical column names and q_tilde added."""
    return add_surface_charge(standardize_columns(load_csv_dataset(path), COLUMN_ALIASES))


def audit_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Consistency checks on the COMSOL dataset, one row per check."""
    inputs = [*GROUP_COLUMNS, FEATURE_CHARGE, FEATURE_PARTICLE_DIAMETER]
    d_p = df[FEATURE_PARTICLE_DIAMETER]
    per_size = df.groupby(FEATURE_PARTICLE_DIAMETER)[FEATURE_SURFACE_CHARGE].agg(["min", "max"])
    mass = df[FEATURE_CHARGE] / df[CHARGE_TO_MASS]
    mass_coefficient = mass / d_p**3
    counts = df[TARGET_COLLISION] * df[FEATURE_PARTICLE_COUNT]

    rows = [
        ("rows", len(df), ""),
        ("missing values", int(df.isna().sum().sum()), "should be 0"),
        ("duplicate rows", int(df.duplicated().sum()), "should be 0"),
        ("duplicate input rows", int(df.duplicated(subset=inputs).sum()), "no replicates"),
        ("operating points (D, v_f, V)", int(df.groupby(GROUP_COLUMNS).ngroups), "grouping unit"),
        ("particle sizes", int(d_p.nunique()), ""),
        ("N values per d_p (max)", int(df.groupby(FEATURE_PARTICLE_DIAMETER)[FEATURE_PARTICLE_COUNT].nunique().max()), "1 means N is fixed by d_p"),
    ]
    for target in [TARGET_COLLISION, TARGET_REBOUND, TARGET_COLLECTION]:
        outside = int(((df[target] < 0) | (df[target] > 1)).sum())
        rows.append((f"{target} outside [0, 1]", outside, "should be 0"))
        rows.append((f"{target} exactly 1", int((df[target] == 1).sum()), "saturated rows"))
    rows += [
        ("q_tilde min, spread over d_p (rel.)", float(per_size["min"].std() / per_size["min"].mean()), "small: square-diameter law holds"),
        ("q_tilde max, spread over d_p (rel.)", float(per_size["max"].std() / per_size["max"].mean()), "small: square-diameter law holds"),
        ("q_tilde lower bound", float(df[FEATURE_SURFACE_CHARGE].min()), "1e-16 C/um^2"),
        ("q_tilde upper bound", float(df[FEATURE_SURFACE_CHARGE].max()), "1e-16 C/um^2; sampled range, not a derived limit"),
        ("m_p / d_p^3 coefficient of variation", float(mass_coefficient.std() / mass_coefficient.mean()), "small: Q_p/m_p is derived from Q_p and d_p"),
        ("implied density (kg/m^3)", float(mass_coefficient.mean() * 1e18 * 6 / np.pi), "from m_p = rho pi d_p^3 / 6"),
        ("eta_col - eta_c (1 - R_f), max abs", float((df[TARGET_COLLECTION] - df[TARGET_COLLISION] * (1 - df[TARGET_REBOUND])).abs().max()), "0 if eta_col is exactly the product"),
        ("eta_c * N integer (fraction of rows)", float((np.abs(counts - np.round(counts)) < 1e-3).mean()), "low: targets are not plain particle counts"),
    ]
    return pd.DataFrame(rows, columns=["check", "value", "note"])


def group_labels(df: pd.DataFrame) -> np.ndarray:
    """Integer label of each row's operating point (D, v_f, V)."""
    return df.groupby(GROUP_COLUMNS, sort=True).ngroup().to_numpy()


def grouped_split(
    df: pd.DataFrame, test_fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Train/test row indices with whole operating points held out."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=group_labels(df)))
    return train_idx, test_idx


def design_bounds(df: pd.DataFrame, features: list[str]) -> dict[str, tuple[float, float]]:
    """Dataset range of each feature, used to clip perturbed inputs."""
    return {name: (float(df[name].min()), float(df[name].max())) for name in features}


# ---------------------------------------------------------------------------------------
# Surrogates
# ---------------------------------------------------------------------------------------


class lightgbm_factory:
    """Builder of LightGBM regressors; subsample_freq=1 so that row subsampling is active.

    A class rather than a closure so that fitted ensembles can be pickled.
    """

    def __init__(self, params: dict):
        self.params = params

    def __call__(self, seed: int):
        return lgb.LGBMRegressor(
            **self.params, subsample_freq=1, random_state=seed, n_jobs=1, verbosity=-1
        )


class histgb_factory:
    """Builder of scikit-learn HistGradientBoosting regressors (picklable)."""

    def __init__(self, params: dict):
        self.params = params

    def __call__(self, seed: int):
        return HistGradientBoostingRegressor(**self.params, early_stopping=False, random_state=seed)


class BootstrapEnsemble:
    """Members fitted on bootstrap resamples; their spread is the model-uncertainty proxy."""

    def __init__(self, make_model: Callable[[int], object], n_members: int = 30, seed: int = 0, n_jobs: int = -1):
        self.make_model = make_model
        self.n_members = n_members
        self.seed = seed
        self.n_jobs = n_jobs
        self.members_: list = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BootstrapEnsemble":
        X, y = np.asarray(X, float), np.asarray(y, float)
        rng = np.random.default_rng(self.seed)
        samples = [rng.integers(0, len(X), len(X)) for _ in range(self.n_members)]

        def fit_member(m: int, idx: np.ndarray):
            return self.make_model(self.seed * 1000 + m).fit(X[idx], y[idx])

        self.members_ = Parallel(n_jobs=self.n_jobs)(
            delayed(fit_member)(m, idx) for m, idx in enumerate(samples)
        )
        return self

    def predict_members(self, X: np.ndarray) -> np.ndarray:
        """Member predictions clipped to [0, 1], shape (n_members, n_points)."""
        X = np.asarray(X, float)
        return np.clip(np.stack([member.predict(X) for member in self.members_]), 0.0, 1.0)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        members = self.predict_members(X)
        return members.mean(axis=0), members.std(axis=0, ddof=1)


class GaussianProcessSurrogate:
    """GP with an ARD Matern kernel and a white-noise term, on min-max scaled inputs.

    `predict` returns the latent (model) standard deviation, comparable to an ensemble
    spread; `noise_std_` is the fitted observation noise in target units.
    """

    def __init__(self, n_restarts: int = 2, seed: int = 0):
        self.n_restarts = n_restarts
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcessSurrogate":
        self.scaler_ = MinMaxScaler().fit(X)
        Xs = self.scaler_.transform(X)
        kernel = ConstantKernel(1.0, (1e-3, 1e2)) * Matern(
            length_scale=np.full(Xs.shape[1], 0.3), length_scale_bounds=(1e-2, 1e2), nu=2.5
        ) + WhiteKernel(1e-2, (1e-6, 1.0))
        gp = GaussianProcessRegressor(
            kernel, normalize_y=True, n_restarts_optimizer=self.n_restarts, random_state=self.seed
        ).fit(Xs, y)
        noise = gp.kernel_.k2.noise_level
        # Refit with the noise moved into alpha: its predictive std then excludes noise.
        self.gp_ = GaussianProcessRegressor(
            gp.kernel_.k1, alpha=noise, normalize_y=True, optimizer=None
        ).fit(Xs, y)
        self.kernel_ = gp.kernel_
        self.noise_std_ = float(np.sqrt(noise) * np.std(y))
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, std = self.gp_.predict(self.scaler_.transform(X), return_std=True)
        return np.clip(mean, 0.0, 1.0), std


def _train_network(
    X: np.ndarray, y: np.ndarray, hidden: int, depth: int, epochs: int, weight_decay: float, seed: int
):
    """One smooth MLP (SiLU layers, sigmoid output so predictions stay in [0, 1])."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    layers, width = [], X.shape[1]
    for _ in range(depth):
        layers += [nn.Linear(width, hidden), nn.SiLU()]
        width = hidden
    net = nn.Sequential(*layers, nn.Linear(width, 1), nn.Sigmoid())
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32).unsqueeze(1)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=weight_decay)
    batches_per_epoch = int(np.ceil(len(X) / 128))
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3e-3, total_steps=epochs * batches_per_epoch
    )
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(X), generator=generator).split(128):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(Xt[batch]), yt[batch])
            loss.backward()
            optimizer.step()
            schedule.step()
    return net.eval()


class NeuralEnsemble:
    """Deep ensemble of smooth MLPs differing in initialisation and batch order.

    Unlike tree ensembles, its predictions change continuously with the inputs, so small
    operating perturbations between the grid levels of v_f and V give a real response.
    """

    def __init__(
        self,
        n_members: int = 20,
        hidden: int = 64,
        depth: int = 3,
        epochs: int = 400,
        weight_decay: float = 1e-4,
        log_inputs: bool = False,
        seed: int = 0,
        n_jobs: int = -1,
    ):
        self.n_members = n_members
        self.log_inputs = log_inputs
        self.hidden = hidden
        self.depth = depth
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.seed = seed
        self.n_jobs = n_jobs

    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Optional log of the (all positive) inputs; physical effects are largely multiplicative."""
        X = np.asarray(X, float)
        return np.log(X) if self.log_inputs else X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NeuralEnsemble":
        self.scaler_ = StandardScaler().fit(self._transform(X))
        Xs = self.scaler_.transform(self._transform(X))
        self.members_ = Parallel(n_jobs=self.n_jobs)(
            delayed(_train_network)(
                Xs, np.asarray(y, float), self.hidden, self.depth, self.epochs,
                self.weight_decay, self.seed * 1000 + m,
            )
            for m in range(self.n_members)
        )
        return self

    def to(self, device: str) -> "NeuralEnsemble":
        """Move the members to a torch device ("cpu" or "cuda") for prediction."""
        self.members_ = [member.to(device) for member in self.members_]
        self.device_ = device
        return self

    def predict_members(self, X: np.ndarray) -> np.ndarray:
        import torch

        device = getattr(self, "device_", "cpu")
        Xt = torch.as_tensor(
            self.scaler_.transform(self._transform(X)), dtype=torch.float32, device=device
        )
        with torch.no_grad():
            out = torch.stack([member(Xt)[:, 0] for member in self.members_])
        return out.cpu().numpy().astype(float)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        members = self.predict_members(X)
        return members.mean(axis=0), members.std(axis=0, ddof=1)


class ColumnSurrogate:
    """Feeds a surrogate only its own input columns, so surrogates can use different inputs."""

    def __init__(self, surrogate, columns: list[str]):
        self.surrogate = surrogate
        self.columns = list(columns)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ColumnSurrogate":
        self.surrogate.fit(X[self.columns].to_numpy(), y)
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.surrogate.predict(X[self.columns].to_numpy())


# ---------------------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------------------

LIGHTGBM_SPACE = {
    "n_estimators": randint(100, 800),
    "learning_rate": loguniform(0.01, 0.2),
    "num_leaves": randint(8, 64),
    "min_child_samples": randint(5, 40),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "reg_lambda": loguniform(1e-3, 10),
}
HISTGB_SPACE = {
    "max_iter": randint(100, 800),
    "learning_rate": loguniform(0.01, 0.2),
    "max_leaf_nodes": randint(8, 64),
    "min_samples_leaf": randint(5, 40),
    "max_features": uniform(0.6, 0.4),
    "l2_regularization": loguniform(1e-3, 10),
}


def tune_gbm(
    kind: str, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_iter: int = 30, seed: int = 0
) -> tuple[dict, float]:
    """Random search under grouped 5-fold CV. Returns (best params, CV RMSE)."""
    if kind == "lightgbm":
        estimator = lgb.LGBMRegressor(subsample_freq=1, random_state=seed, n_jobs=1, verbosity=-1)
        space = LIGHTGBM_SPACE
    else:
        estimator = HistGradientBoostingRegressor(early_stopping=False, random_state=seed)
        space = HISTGB_SPACE
    search = RandomizedSearchCV(
        estimator,
        space,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=5),
        random_state=seed,
        n_jobs=-1,
    ).fit(X, y, groups=groups)
    params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    return params, float(-search.best_score_)


def out_of_fold(
    make_surrogate: Callable[[], object],
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Grouped out-of-fold predictive mean and std on the training set."""
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))

    def rows(idx: np.ndarray):
        return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]

    def run_fold(fit_idx: np.ndarray, val_idx: np.ndarray):
        return make_surrogate().fit(rows(fit_idx), y[fit_idx]).predict(rows(val_idx))

    results = Parallel(n_jobs=n_jobs)(delayed(run_fold)(f, v) for f, v in folds)
    mean, std = np.empty(len(y)), np.empty(len(y))
    for (_, val_idx), (fold_mean, fold_std) in zip(folds, results):
        mean[val_idx], std[val_idx] = fold_mean, fold_std
    return mean, std


# ---------------------------------------------------------------------------------------
# Uncertainty calibration and metrics
# ---------------------------------------------------------------------------------------


def fit_noise_std(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Homoscedastic noise s that maximises the Gaussian likelihood with variance std**2 + s**2."""
    err2 = (y - mean) ** 2

    def nll(log_s: float) -> float:
        var = std**2 + np.exp(2 * log_s) + 1e-12
        return float(np.mean(np.log(var) + err2 / var))

    result = minimize_scalar(nll, bounds=(np.log(1e-5), np.log(1.0)), method="bounded")
    return float(np.exp(result.x))


def conformal_quantiles(
    y: np.ndarray, mean: np.ndarray, std: np.ndarray, levels=COVERAGE_LEVELS
) -> dict[float, float]:
    """Split-conformal multipliers q so that mean +/- q * std covers each level."""
    scores = np.abs(y - mean) / np.maximum(std, 1e-12)
    n = len(scores)
    return {
        level: float(np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n), method="higher"))
        for level in levels
    }


@dataclass
class VarianceModel:
    """Predictive variance (scale * model_std)**2 + noise_std**2, fitted on out-of-fold data.

    The first term depends on the design and is the calibrated model uncertainty used in
    the optimisation penalties; the second is a constant floor (simulation scatter and
    misfit the ensemble does not see) that does not change which design is preferred.
    """

    scale: float
    noise_std: float

    def model_std(self, std: np.ndarray) -> np.ndarray:
        return self.scale * std

    def total_std(self, std: np.ndarray) -> np.ndarray:
        return np.sqrt((self.scale * std) ** 2 + self.noise_std**2)


def fit_variance_model(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> VarianceModel:
    """Maximum-likelihood (scale, noise) for a Gaussian with variance (c std)^2 + s^2."""
    from scipy.optimize import minimize

    err2 = (y - mean) ** 2

    def nll(params: np.ndarray) -> float:
        var = (np.exp(params[0]) * std) ** 2 + np.exp(2 * params[1]) + 1e-12
        return float(np.mean(np.log(var) + err2 / var))

    start = np.array([0.0, np.log(np.sqrt(err2.mean()) / 2)])
    result = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    return VarianceModel(float(np.exp(result.x[0])), float(np.exp(result.x[1])))


@dataclass
class CalibratedUncertainty:
    """Calibration fitted on out-of-fold training predictions, applied unchanged to test."""

    noise_std: float
    conformal: dict[float, float]

    def total_std(self, std: np.ndarray) -> np.ndarray:
        return np.sqrt(std**2 + self.noise_std**2)


def calibrate(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> CalibratedUncertainty:
    noise = fit_noise_std(y, mean, std)
    total = np.sqrt(std**2 + noise**2)
    return CalibratedUncertainty(noise, conformal_quantiles(y, mean, total))


def point_metrics(y: np.ndarray, mean: np.ndarray) -> dict[str, float]:
    err = y - mean
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "R2": float(1 - np.sum(err**2) / np.sum((y - y.mean()) ** 2)),
    }


def uncertainty_metrics(
    y: np.ndarray, mean: np.ndarray, std: np.ndarray, calibration: CalibratedUncertainty
) -> dict[str, float]:
    """Ranking, coverage and likelihood of the raw and calibrated uncertainty."""
    abs_err = np.abs(y - mean)
    total = calibration.total_std(std)
    out = {
        "spearman_std_abs_err": float(spearmanr(std, abs_err).statistic),
        "mean_model_std": float(std.mean()),
        "noise_std": calibration.noise_std,
        "nll_total": float(np.mean(0.5 * np.log(2 * np.pi * total**2) + 0.5 * (abs_err / total) ** 2)),
    }
    for level in COVERAGE_LEVELS:
        z = norm.ppf(0.5 + level / 2)
        q = calibration.conformal[level]
        out[f"cov{int(level * 100)}_model_std"] = float(np.mean(abs_err <= z * np.maximum(std, 1e-12)))
        out[f"cov{int(level * 100)}_total_std"] = float(np.mean(abs_err <= z * total))
        out[f"cov{int(level * 100)}_conformal"] = float(np.mean(abs_err <= q * total))
        out[f"width{int(level * 100)}_conformal"] = float(np.mean(2 * q * total))
    return out


def retention_curve(
    y: np.ndarray, mean: np.ndarray, std: np.ndarray, fractions=np.linspace(0.1, 1.0, 10)
) -> pd.DataFrame:
    """RMSE of the points kept when the most uncertain (or, for the oracle, worst) are dropped."""
    err2 = (y - mean) ** 2
    by_std, by_err = np.argsort(std), np.argsort(err2)
    rows = []
    for fraction in fractions:
        k = max(1, int(round(fraction * len(y))))
        rows.append(
            {
                "kept_fraction": float(fraction),
                "rmse_by_std": float(np.sqrt(err2[by_std[:k]].mean())),
                "rmse_oracle": float(np.sqrt(err2[by_err[:k]].mean())),
                "rmse_all": float(np.sqrt(err2.mean())),
            }
        )
    return pd.DataFrame(rows)


def binned_calibration(y: np.ndarray, mean: np.ndarray, std: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """RMSE against mean predicted std in equal-count bins of std."""
    order = np.argsort(std)
    rows = []
    for chunk in np.array_split(order, n_bins):
        rows.append(
            {
                "mean_std": float(std[chunk].mean()),
                "rmse": float(np.sqrt(np.mean((y[chunk] - mean[chunk]) ** 2))),
                "n": len(chunk),
            }
        )
    return pd.DataFrame(rows)


def region_labels(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Edge flag and nearest-training-point distance (min-max scaled) for each test row."""
    scaler = MinMaxScaler().fit(train[features])
    distance, _ = NearestNeighbors(n_neighbors=1).fit(scaler.transform(train[features])).kneighbors(
        scaler.transform(test[features])
    )
    lo, hi = train[features].min(), train[features].max()
    tol = 0.02 * (hi - lo)
    edge = ((test[features] <= lo + tol) | (test[features] >= hi - tol)).any(axis=1)
    distance = distance[:, 0]
    tercile = pd.qcut(distance, 3, labels=["near", "mid", "far"])
    return pd.DataFrame(
        {"edge": edge.to_numpy(), "nn_distance": distance, "distance_tercile": np.asarray(tercile)},
        index=test.index,
    )


# ---------------------------------------------------------------------------------------
# Operating-condition perturbations
# ---------------------------------------------------------------------------------------


def perturb(
    X: pd.DataFrame,
    level: float,
    n_draws: int,
    bounds: dict[str, tuple[float, float]],
    features: list[str] = PERTURBED_FEATURES,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Multiplicative Uniform(-level, level) perturbations, clipped to the data range.

    Returns the stacked realisations (design-major, n_draws rows per design) and the
    fraction of draws clipped for each feature. The same epsilon draws are reused for
    every design (common random numbers). Q_p is recomputed from the perturbed q_tilde,
    so it stays within the per-size charge range.
    """
    rng = np.random.default_rng(seed)
    eps = rng.uniform(-level, level, size=(n_draws, len(features)))
    stacked = X.loc[X.index.repeat(n_draws)].reset_index(drop=True)
    clipped = {}
    for j, name in enumerate(features):
        values = stacked[name].to_numpy() * (1 + np.tile(eps[:, j], len(X)))
        lo, hi = bounds[name]
        clipped[name] = float(np.mean((values < lo) | (values > hi)))
        stacked[name] = np.clip(values, lo, hi)
    if FEATURE_CHARGE in stacked.columns:
        sync_charge(stacked)
    return stacked, pd.DataFrame([clipped])


def variance_decomposition(
    mean: np.ndarray, model_std: np.ndarray, n_designs: int, n_draws: int
) -> pd.DataFrame:
    """Law of total variance over the surrogate's model uncertainty and perturbation draws k.

    *mean* and *model_std* are the surrogate's predictive mean and std at each realisation,
    design-major (n_draws per design). For an ensemble these are E_m and the member std.
    Returns, per design, the expected model variance E_k[Var_m] and the operating
    variance Var_k[E_m]; they add up to the total variance without double-counting.
    """
    mean = mean.reshape(n_designs, n_draws)
    model_var = (model_std.reshape(n_designs, n_draws) ** 2).mean(axis=1)
    operating_var = mean.var(axis=1, ddof=1)
    return pd.DataFrame(
        {
            "mean": mean.mean(axis=1),
            "model_std": np.sqrt(model_var),
            "operating_std": np.sqrt(operating_var),
            "total_std": np.sqrt(model_var + operating_var),
        }
    )
