"""Multi-objective optimisation helpers built on pymoo."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.optimize import minimize


@dataclass
class OptimizationResult:
    """Tabular results from a Pareto optimisation run."""

    all_solutions: pd.DataFrame
    pareto_front: pd.DataFrame
    raw_result: object


class SurrogateOptimizationProblem(Problem):
    """Optimise collision efficiency and rebound using trained surrogate models."""

    def __init__(
        self,
        collision_model,
        rebound_model,
        lower_bounds: Sequence[float],
        upper_bounds: Sequence[float],
    ):
        super().__init__(
            n_var=len(lower_bounds),
            n_obj=2,
            n_constr=4,
            xl=np.array(lower_bounds, dtype=float),
            xu=np.array(upper_bounds, dtype=float),
        )
        self.collision_model = collision_model
        self.rebound_model = rebound_model

    def _evaluate(self, x, out, *args, **kwargs):
        collision_eff = self.collision_model.predict(x)
        rebound = self.rebound_model.predict(x)

        out["G"] = np.column_stack(
            [
                collision_eff - 1.0,
                -collision_eff,
                rebound - 1.0,
                -rebound,
            ]
        )

        collision_norm = _safe_min_max_scale(collision_eff)
        rebound_norm = _safe_min_max_scale(rebound)
        out["F"] = np.column_stack([-collision_norm, rebound_norm])


def run_nsga2_optimization(
    collision_model,
    rebound_model,
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
    feature_names: Sequence[str],
    pop_size: int = 1000,
    n_gen: int = 200,
    seed: int = 42,
    verbose: bool = False,
) -> OptimizationResult:
    """Run NSGA-II and return all solutions plus the rank-0 Pareto front."""
    problem = SurrogateOptimizationProblem(
        collision_model=collision_model,
        rebound_model=rebound_model,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )

    algorithm = NSGA2(
        pop_size=pop_size,
        crossover=SBX(prob=0.9, eta=25),
        mutation=PolynomialMutation(prob=0.8, eta=30),
        eliminate_duplicates=True,
    )

    result = minimize(problem, algorithm, termination=("n_gen", n_gen), seed=seed, verbose=verbose)
    population = result.pop
    x_all = population.get("X")
    ranks = population.get("rank")

    collision_eff = collision_model.predict(x_all)
    rebound = rebound_model.predict(x_all)

    all_solutions = pd.DataFrame(x_all, columns=list(feature_names))
    all_solutions["Collision Efficiency(Maximised)"] = collision_eff
    all_solutions["Rebound(Minimised)"] = rebound
    all_solutions["Rank"] = ranks

    pareto_front = all_solutions[all_solutions["Rank"] == 0].reset_index(drop=True)
    return OptimizationResult(
        all_solutions=all_solutions,
        pareto_front=pareto_front,
        raw_result=result,
    )


def _safe_min_max_scale(values: np.ndarray) -> np.ndarray:
    """Scale values to 0..1 while handling constant populations."""
    value_range = values.max() - values.min()
    if value_range == 0:
        return np.zeros_like(values, dtype=float)
    return (values - values.min()) / value_range
