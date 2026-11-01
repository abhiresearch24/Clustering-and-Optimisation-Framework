"""Particle-size-specific deterministic, model-aware and combined robust NSGA-II.

For one fixed particle diameter d_p the decision variables are D, v_f, V and q_tilde.
Every candidate is scored by a NN ensemble for eta_c (maximised) and R_f (minimised):

A. deterministic: ensemble mean at the nominal design.
B. model-aware:   mean -/+ lambda * calibrated model std at the nominal design.
C. robust:        mean over K perturbed realisations (V, v_f, q_tilde drift by +/-a)
                  -/+ lambda * sqrt(E_k[model var] + Var_k[mean]) (law of total variance).

For C at level a, nominal V and v_f are restricted to [low / (1 - a), high / (1 + a)], so
drift never leaves the data range. Otherwise clipping at the bounds would hide drift and
make boundary designs look falsely stable. q_tilde keeps its full range: at the charge cap
the drift is one-sided, because a particle cannot hold more than the sampled maximum.

During a run, the same K perturbation draws are used for every candidate (common random
numbers), so the objectives are deterministic functions of the design. Final designs
are re-scored with fresh, independent draws.
"""

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.optimize import minimize

from .config import (
    FEATURE_COLLECTOR_DIAMETER,
    FEATURE_FLOW_VELOCITY,
    FEATURE_PARTICLE_DIAMETER,
    FEATURE_VOLTAGE,
    OUTPUT_DIR,
    SHORT_NAMES,
)
from .runtime import resolve_device
from .uncertainty import (
    DESIGN_COLUMNS,
    FEATURE_SURFACE_CHARGE,
    PERTURBED_FEATURES,
    VarianceModel,
    sync_charge,
)

DECISION_VARIABLES = [
    FEATURE_COLLECTOR_DIAMETER,
    FEATURE_FLOW_VELOCITY,
    FEATURE_VOLTAGE,
    FEATURE_SURFACE_CHARGE,
]

# lambda = 1.645 makes mean - lambda * std the 5% lower quantile under a normal approximation.
DEFAULT_LAMBDA = 1.645
# Drifting inputs whose nominal range is shrunk so that drift stays inside the data.
SHRUNK_FEATURES = [FEATURE_VOLTAGE, FEATURE_FLOW_VELOCITY]
# Hypervolume reference point in (-eta_c, R_f) space: eta_c = 0 and R_f = 1.
HV_REFERENCE = np.array([0.0, 1.0])
# Operating-drift levels of the study, and the levels final designs are assessed at.
DRIFT_LEVELS = (0.01, 0.05, 0.10)
ASSESS_LEVELS = (0.0, *DRIFT_LEVELS)
ROBUST_DIR = OUTPUT_DIR / "robust"
DEFAULT_MODELS_PATH = ROBUST_DIR / "models" / "surrogates.joblib"


@dataclass
class Method:
    """One optimisation strategy: perturbation level 0 means no operating drift."""

    name: str
    use_model_std: bool
    level: float = 0.0
    lam: float = DEFAULT_LAMBDA
    # Design range shrunk as for this drift level; None means use `level` (see nominal_bounds).
    domain_level: float | None = None

    @property
    def search_level(self) -> float:
        return self.level if self.domain_level is None else self.domain_level

    @property
    def label(self) -> str:
        if not self.use_model_std and self.level == 0:
            return "A deterministic"
        if self.level == 0:
            return f"B model-aware (lambda={self.lam:g})"
        return f"C robust {self.level:.0%} (lambda={self.lam:g})"


@dataclass
class Surrogate:
    """A fitted ensemble for one target with its out-of-fold variance model."""

    model: object
    variance: VarianceModel


@dataclass
class RobustEvaluator:
    """Scores designs at one particle size under a perturbation level with fixed draws."""

    surrogates: dict[str, Surrogate]
    d_p: float
    bounds: dict[str, tuple[float, float]]
    level: float = 0.0
    n_draws: int = 64
    seed: int = 0
    eps_: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.eps_ = rng.uniform(-self.level, self.level, size=(self.n_draws, len(PERTURBED_FEATURES)))

    def designs_frame(self, X: np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame(np.asarray(X, float), columns=DECISION_VARIABLES)
        frame[FEATURE_PARTICLE_DIAMETER] = self.d_p
        return sync_charge(frame)[DESIGN_COLUMNS]

    def realisations(self, X: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
        """Perturbed copies (design-major) and, per design, the fraction of clipped draws."""
        designs = self.designs_frame(X)
        k = self.n_draws if self.level > 0 else 1
        stacked = designs.loc[designs.index.repeat(k)].reset_index(drop=True)
        clipped = np.zeros(len(stacked), bool)
        if self.level > 0:
            for j, name in enumerate(PERTURBED_FEATURES):
                values = stacked[name].to_numpy() * (1 + np.tile(self.eps_[:, j], len(designs)))
                lo, hi = self.bounds[name]
                clipped |= (values < lo) | (values > hi)
                stacked[name] = np.clip(values, lo, hi)
            sync_charge(stacked)
        return stacked, clipped.reshape(len(designs), k).mean(axis=1)

    def evaluate(self, X: np.ndarray) -> pd.DataFrame:
        """Nominal and robust statistics for every design (one row per design)."""
        n = len(X)
        out = {}
        nominal = self.designs_frame(X)
        stacked, clip_fraction = self.realisations(X)
        k = len(stacked) // n
        for target, surrogate in self.surrogates.items():
            short = SHORT_NAMES[target]
            mean0, std0 = surrogate.model.predict(nominal)
            out[f"{short}_nominal"] = mean0
            out[f"{short}_model_std_nominal"] = surrogate.variance.model_std(std0)
            mean, std = surrogate.model.predict(stacked)
            mean, model_std = mean.reshape(n, k), surrogate.variance.model_std(std).reshape(n, k)
            model_var = (model_std**2).mean(axis=1)
            operating_var = mean.var(axis=1, ddof=1) if k > 1 else np.zeros(n)
            out[f"{short}_mean"] = mean.mean(axis=1)
            out[f"{short}_model_std"] = np.sqrt(model_var)
            out[f"{short}_operating_std"] = np.sqrt(operating_var)
            out[f"{short}_total_std"] = np.sqrt(model_var + operating_var)
            out[f"{short}_noise_std"] = np.full(n, surrogate.variance.noise_std)
        out["clip_fraction"] = clip_fraction
        return pd.DataFrame(out)


def objectives(stats: pd.DataFrame, method: Method) -> np.ndarray:
    """Minimisation objectives (-eta_c score, R_f score) of a method."""
    if method.level > 0:
        eta, rf = stats["eta_c_mean"], stats["R_f_mean"]
        eta_std, rf_std = stats["eta_c_total_std"], stats["R_f_total_std"]
    else:
        eta, rf = stats["eta_c_nominal"], stats["R_f_nominal"]
        eta_std, rf_std = stats["eta_c_model_std_nominal"], stats["R_f_model_std_nominal"]
    lam = method.lam if (method.use_model_std or method.level > 0) else 0.0
    return np.column_stack([-(eta - lam * eta_std), rf + lam * rf_std])


class SizeProblem(Problem):
    """NSGA-II problem for one particle size and one method."""

    def __init__(self, evaluator: RobustEvaluator, method: Method):
        self.evaluator = evaluator
        self.method = method
        lower = np.array([evaluator.bounds[name][0] for name in DECISION_VARIABLES])
        upper = np.array([evaluator.bounds[name][1] for name in DECISION_VARIABLES])
        super().__init__(n_var=len(DECISION_VARIABLES), n_obj=2, xl=lower, xu=upper)

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = objectives(self.evaluator.evaluate(x), self.method)


def nominal_bounds(bounds: dict[str, tuple[float, float]], level: float) -> dict[str, tuple[float, float]]:
    """Decision bounds for a method optimised at drift *level* (see module docstring)."""
    shrunk = dict(bounds)
    for name in SHRUNK_FEATURES:
        lo, hi = bounds[name]
        shrunk[name] = (lo / (1 - level), hi / (1 + level))
    return shrunk


def optimise(
    surrogates: dict[str, Surrogate],
    d_p: float,
    bounds: dict[str, tuple[float, float]],
    method: Method,
    n_draws: int = 64,
    pop_size: int = 100,
    n_gen: int = 150,
    seed: int = 0,
) -> pd.DataFrame:
    """Run NSGA-II; return the final non-dominated designs with their objective values."""
    evaluator = RobustEvaluator(surrogates, d_p, bounds, method.level, n_draws, seed=seed + 1)
    algorithm = NSGA2(
        pop_size=pop_size,
        crossover=SBX(prob=0.9, eta=15),
        mutation=PolynomialMutation(eta=20),
        eliminate_duplicates=True,
    )
    problem = SizeProblem(evaluator, method)
    decision = nominal_bounds(bounds, method.search_level)
    problem.xl = np.array([decision[name][0] for name in DECISION_VARIABLES])
    problem.xu = np.array([decision[name][1] for name in DECISION_VARIABLES])
    result = minimize(problem, algorithm, ("n_gen", n_gen), seed=seed)
    X, F = np.atleast_2d(result.X), np.atleast_2d(result.F)
    front = pd.DataFrame(X, columns=DECISION_VARIABLES)
    front["score_eta_c"], front["score_R_f"] = -F[:, 0], F[:, 1]
    return front.sort_values("score_eta_c").reset_index(drop=True)


def compromise_index(eta_c: np.ndarray, rebound: np.ndarray) -> int:
    """Front point closest to the ideal (max eta_c, min R_f) after min-max normalisation."""
    eta_span = max(eta_c.max() - eta_c.min(), 1e-12)
    rf_span = max(rebound.max() - rebound.min(), 1e-12)
    distance = np.hypot((eta_c.max() - eta_c) / eta_span, (rebound - rebound.min()) / rf_span)
    return int(np.argmin(distance))


def assess(
    surrogates: dict[str, Surrogate],
    d_p: float,
    bounds: dict[str, tuple[float, float]],
    designs: pd.DataFrame,
    levels: tuple[float, ...],
    n_draws: int = 256,
    seed: int = 12345,
    lam: float = DEFAULT_LAMBDA,
) -> pd.DataFrame:
    """Re-score designs at every perturbation level with fresh, independent draws.

    Returns one row per design and level, with the nominal prediction, the robust mean, the
    std components and the lambda-quantile scores (eta_c low quantile, R_f high quantile).
    """
    frames = []
    X = designs[DECISION_VARIABLES].to_numpy()
    for level in levels:
        stats = RobustEvaluator(surrogates, d_p, bounds, level, n_draws, seed=seed).evaluate(X)
        stats["eta_c_low"] = stats["eta_c_mean"] - lam * stats["eta_c_total_std"]
        stats["R_f_high"] = stats["R_f_mean"] + lam * stats["R_f_total_std"]
        stats["level"] = level
        frames.append(pd.concat([designs.reset_index(drop=True), stats], axis=1))
    return pd.concat(frames, ignore_index=True)


def hypervolume(eta_c: np.ndarray, rebound: np.ndarray) -> float:
    """Hypervolume of (eta_c, R_f) points in (-eta_c, R_f) space; reference (0, 1)."""
    points = np.column_stack([-np.asarray(eta_c), np.asarray(rebound)])
    points = points[(points < HV_REFERENCE).all(axis=1)]
    return float(HV(ref_point=HV_REFERENCE)(points)) if len(points) else 0.0


def hypervolume_table(assessed: pd.DataFrame, run_columns: list[str]) -> pd.DataFrame:
    """Worst-case and nominal hypervolume of every run's design set at every assessed level."""
    rows = []
    for keys, frame in assessed.groupby([*run_columns, "level"]):
        rows.append({**dict(zip([*run_columns, "level"], keys)),
                     "hv_worst_case": hypervolume(frame["eta_c_low"], frame["R_f_high"]),
                     "hv_nominal": hypervolume(frame["eta_c_nominal"], frame["R_f_nominal"])})
    return pd.DataFrame(rows)


def front_compromise(front: pd.DataFrame) -> int:
    """design_id of a front's compromise design, picked on the run's own scores."""
    i = compromise_index(front["score_eta_c"].to_numpy(), front["score_R_f"].to_numpy())
    return int(front["design_id"].iloc[i])


def load_surrogates(path: str | Path = DEFAULT_MODELS_PATH, device: str = "auto") -> dict:
    """Cached {"surrogates", "calibration"} of the robust study, NN members moved to *device*."""
    cached = joblib.load(path)
    move_to_device(cached["surrogates"]["nn"], device)
    return cached


def move_to_device(nn: dict[str, Surrogate], device: str = "auto") -> None:
    device = resolve_device(device)
    for surrogate in nn.values():
        surrogate.model.surrogate.to(device)
