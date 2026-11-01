"""Multi-objective optimisation helpers built on pymoo.

Decision variables are always in physical units. Each surrogate applies its own fitted scaler
(see ``modeling.predict_with_model_bundle``), so no scaler from another stage leaks in here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.optimize import minimize

from .clustering import ClusterResult, membership_margin
from .config import TARGET_COLLISION, TARGET_REBOUND
from .modeling import ModelBundle, predict_with_model_bundle

OBJECTIVE_LABELS = {
    TARGET_COLLISION: "Collision Efficiency(Maximised)",
    TARGET_REBOUND: "Rebound(Minimised)",
}


@dataclass
class DesignSpace:
    """Box bounds on the free variables plus physics couplings between features.

    dependent:   feature -> (source feature, source grid, values); interpolated, not optimised.
    conditional: feature -> (source feature, source grid, lower limits, upper limits);
                 enforced as inequality constraints.
    fixed:       feature -> constant value held for every candidate (e.g. one particle size).
    """

    variable_names: list[str]
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    dependent: dict[str, tuple[str, np.ndarray, np.ndarray]] = field(default_factory=dict)
    conditional: dict[str, tuple[str, np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    fixed: dict[str, float] = field(default_factory=dict)

    @property
    def n_conditional_constraints(self) -> int:
        return 2 * len(self.conditional)

    def expand(self, x: np.ndarray) -> pd.DataFrame:
        """Turn free-variable vectors into full feature rows, filling dependent features."""
        frame = pd.DataFrame(np.atleast_2d(x), columns=self.variable_names)
        for feature, value in self.fixed.items():
            frame[feature] = value
        for feature, (source, grid, values) in self.dependent.items():
            frame[feature] = np.interp(frame[source], grid, values)
        return frame

    def conditional_violation(self, frame: pd.DataFrame) -> np.ndarray:
        """Return pymoo-style constraint values (<= 0 feasible), relative to each feature's span."""
        columns = []
        for feature, (source, grid, lower, upper) in self.conditional.items():
            low = np.interp(frame[source], grid, lower)
            high = np.interp(frame[source], grid, upper)
            span = max(float(np.max(upper) - np.min(lower)), np.finfo(float).tiny)
            columns.extend([(low - frame[feature]) / span, (frame[feature] - high) / span])
        if not columns:
            return np.empty((len(frame), 0))
        return np.column_stack(columns)


def fix_feature(design_space: DesignSpace, feature: str, value: float) -> DesignSpace:
    """Copy of *design_space* with *feature* held at *value* and removed from the variables."""
    keep = [i for i, name in enumerate(design_space.variable_names) if name != feature]
    return DesignSpace(
        variable_names=[design_space.variable_names[i] for i in keep],
        lower_bounds=design_space.lower_bounds[keep],
        upper_bounds=design_space.upper_bounds[keep],
        dependent=dict(design_space.dependent),
        conditional=dict(design_space.conditional),
        fixed={**design_space.fixed, feature: float(value)},
    )


def build_design_space(
    region: pd.DataFrame,
    feature_names: Sequence[str],
    reference: pd.DataFrame | None = None,
    dependent: Mapping[str, str] | None = None,
    conditional: Mapping[str, str] | None = None,
    quantiles: tuple[float, float] = (0.0, 1.0),
    full_range_features: Sequence[str] = (),
) -> DesignSpace:
    """Derive bounds from *region* rows (a cluster, or the full dataset).

    Dependent relations (e.g. N as a function of d_p) come from *reference*, the full dataset,
    because they are physical facts rather than properties of the region. Conditional limits
    (e.g. the charge range available at each d_p) come from *region*. *quantiles* applies to
    both the box bounds and the conditional limits; (0, 1) is the plain min-max.

    Features in *full_range_features* keep the min-max of *reference*. A conditional feature
    keeps the region min-max as its box, because its quantiles are applied per source value
    by the conditional constraint (a single global quantile would cut off whole source levels).
    """
    reference = region if reference is None else reference
    dependent = {
        feature: source
        for feature, source in (dependent or {}).items()
        if feature in feature_names and source in feature_names
    }
    conditional = {
        feature: source
        for feature, source in (conditional or {}).items()
        if feature in feature_names and source in feature_names and feature not in dependent
    }

    variables = [name for name in feature_names if name not in dependent]
    lower = region[variables].quantile(quantiles[0])
    upper = region[variables].quantile(quantiles[1])
    for feature in conditional:
        lower[feature], upper[feature] = region[feature].min(), region[feature].max()
    for feature in full_range_features:
        if feature in variables:
            lower[feature], upper[feature] = reference[feature].min(), reference[feature].max()
    lower, upper = lower.to_numpy(dtype=float), upper.to_numpy(dtype=float)

    dependent_maps = {}
    for feature, source in dependent.items():
        table = reference.groupby(source)[feature].mean().sort_index()
        dependent_maps[feature] = (source, table.index.to_numpy(float), table.to_numpy(float))

    conditional_maps = {}
    for feature, source in conditional.items():
        grouped = region.groupby(source)[feature]
        low_table = grouped.quantile(quantiles[0]).sort_index()
        high_table = grouped.quantile(quantiles[1]).sort_index()
        conditional_maps[feature] = (
            source,
            low_table.index.to_numpy(float),
            low_table.to_numpy(float),
            high_table.to_numpy(float),
        )

    return DesignSpace(variables, lower, upper, dependent_maps, conditional_maps)


@dataclass
class OptimizationResult:
    """Tabular results from a Pareto optimisation run."""

    all_solutions: pd.DataFrame
    pareto_front: pd.DataFrame
    raw_result: object
    history: list[np.ndarray] = field(default_factory=list)


class SurrogateOptimizationProblem(Problem):
    """Optimise surrogate-predicted responses over a physically consistent design space.

    objectives: list of (target, "max" | "min"). Predictions are used unnormalised so that
    objective values are comparable across generations.
    """

    def __init__(
        self,
        design_space: DesignSpace,
        bundles: Mapping[str, ModelBundle],
        objectives: Sequence[tuple[str, str]],
        enforce_physics: bool = True,
        membership: tuple[ClusterResult, int] | None = None,
    ):
        self.design_space = design_space
        self.bundles = dict(bundles)
        self.objectives = list(objectives)
        self.enforce_physics = enforce_physics
        self.membership = membership

        n_constraints = 2 * len(self.objectives)
        if enforce_physics:
            n_constraints += design_space.n_conditional_constraints
        if membership is not None:
            n_constraints += 1

        super().__init__(
            n_var=len(design_space.variable_names),
            n_obj=len(self.objectives),
            n_ieq_constr=n_constraints,
            xl=design_space.lower_bounds,
            xu=design_space.upper_bounds,
        )

    def predict(self, x: np.ndarray) -> pd.DataFrame:
        """Full feature rows plus one predicted column per surrogate."""
        frame = self.design_space.expand(x)
        for target, bundle in self.bundles.items():
            frame[target] = predict_with_model_bundle(bundle, frame).to_numpy()
        return frame

    def _evaluate(self, x, out, *args, **kwargs):
        frame = self.predict(x)
        predictions = [frame[target].to_numpy() for target, _ in self.objectives]

        constraints = []
        for values in predictions:
            constraints.extend([values - 1.0, -values])
        if self.enforce_physics:
            constraints.append(self.design_space.conditional_violation(frame))
        if self.membership is not None:
            cluster_result, cluster = self.membership
            constraints.append(membership_margin(cluster_result, frame, cluster))

        out["G"] = np.column_stack(constraints)
        out["F"] = np.column_stack(
            [-values if sense == "max" else values for values, (_, sense) in
             zip(predictions, self.objectives)]
        )


class _FrontHistory(Callback):
    """Store the feasible non-dominated objective vectors after every generation."""

    def __init__(self):
        super().__init__()
        self.fronts: list[np.ndarray] = []

    def notify(self, algorithm):
        opt = algorithm.opt
        feasible = opt.get("CV").ravel() <= 0
        self.fronts.append(opt.get("F")[feasible].copy())


def run_nsga2_optimization(
    design_space: DesignSpace,
    bundles: Mapping[str, ModelBundle],
    objectives: Sequence[tuple[str, str]] = ((TARGET_COLLISION, "max"), (TARGET_REBOUND, "min")),
    enforce_physics: bool = True,
    membership: tuple[ClusterResult, int] | None = None,
    pop_size: int = 1000,
    n_gen: int = 200,
    seed: int = 42,
    verbose: bool = False,
) -> OptimizationResult:
    """Run NSGA-II and return all solutions (physical units) plus the feasible rank-0 front."""
    problem = SurrogateOptimizationProblem(
        design_space=design_space,
        bundles=bundles,
        objectives=objectives,
        enforce_physics=enforce_physics,
        membership=membership,
    )

    algorithm = NSGA2(
        pop_size=pop_size,
        crossover=SBX(prob=0.9, eta=25),
        mutation=PolynomialMutation(prob=0.8, eta=30),
        eliminate_duplicates=True,
    )

    history = _FrontHistory()
    result = minimize(
        problem,
        algorithm,
        termination=("n_gen", n_gen),
        seed=seed,
        callback=history,
        verbose=verbose,
    )
    population = result.pop

    all_solutions = problem.predict(population.get("X"))
    all_solutions = all_solutions.rename(
        columns={target: OBJECTIVE_LABELS.get(target, target) for target, _ in objectives}
    )
    all_solutions["Rank"] = population.get("rank")
    all_solutions["Feasible"] = population.get("CV").ravel() <= 0
    if design_space.conditional:
        # Reported even when not enforced, so unconstrained baselines can be audited.
        all_solutions["Physics violation"] = design_space.conditional_violation(
            design_space.expand(population.get("X"))
        ).max(axis=1).clip(min=0)

    pareto_mask = (all_solutions["Rank"] == 0) & all_solutions["Feasible"]
    pareto_front = all_solutions[pareto_mask].reset_index(drop=True)
    return OptimizationResult(
        all_solutions=all_solutions,
        pareto_front=pareto_front,
        raw_result=result,
        history=history.fronts,
    )


def _safe_min_max_scale(values: np.ndarray) -> np.ndarray:
    """Scale values to 0..1 while handling constant populations."""
    value_range = values.max() - values.min()
    if value_range == 0:
        return np.zeros_like(values, dtype=float)
    return (values - values.min()) / value_range
