"""Benchmark suite for clustering-guided surrogate multi-objective optimisation.

Each replicate repeats the whole framework on a standard test problem with a known Pareto front:

1. sample training data from the true problem (stands in for expensive simulations),
2. train one surrogate per objective and constraint,
3. predict a large candidate pool and cluster it (inputs + predicted objectives),
4. optimise the surrogate problem with several start strategies and algorithms,
5. score every population on the TRUE problem against the true Pareto front.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.age import AGEMOEA
from pymoo.algorithms.moo.ctaea import CTAEA
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions
from scipy.stats import mannwhitneyu, qmc
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import r2_score, silhouette_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from .benchmark import SubsampledGPR

# name -> (pymoo id, constructor kwargs). Variable counts follow common surrogate-assisted
# EA practice (10 or fewer) so that a few thousand samples can train useful surrogates.
SUITE = {
    "ZDT1": ("zdt1", {"n_var": 10}),
    "ZDT2": ("zdt2", {"n_var": 10}),
    "ZDT3": ("zdt3", {"n_var": 10}),
    "DTLZ2": ("dtlz2", {"n_var": 7, "n_obj": 3}),
    "DTLZ7": ("dtlz7", {"n_var": 10, "n_obj": 3}),
    "C2-DTLZ2": ("c2dtlz2", {"n_var": 7, "n_obj": 3}),
    "MW3": ("mw3", {"n_var": 10}),
    "MW7": ("mw7", {"n_var": 10}),
    "CTP7": ("ctp7", {}),
    "OSY": ("osy", {}),
    "Welded beam": ("welded_beam", {}),
    "Car side impact": ("carside", {}),
}

# Truss2D is left out: its stress objective is not learnable from a few thousand samples
# (hold-out R2 about 0.03 for every surrogate tried), so it would only test surrogate failure.

# Centroid rule: the best cluster is the one whose mean normalised predicted objectives are
# lowest (plus its predicted-infeasible fraction on constrained problems). Pareto-density rule:
# the cluster with the largest fraction of its own points on the predicted Pareto front.
STRATEGIES = [
    "Random start",
    "Surrogate-elite start",
    "Cluster box P10-P90",
    "Cluster-guided start",
    "Best-cluster start",
    "Elite-cluster start",
]


def make_surrogate(kind: str, random_state: int = 0):
    """A regression model wrapped with input scaling."""
    if kind == "hgb":
        model = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, random_state=random_state
        )
    elif kind == "gpr":
        kernel = ConstantKernel() * RBF() + WhiteKernel()
        model = SubsampledGPR(
            GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=random_state),
            max_train=600,
            random_state=random_state,
        )
    elif kind == "mlp":
        model = MLPRegressor(
            hidden_layer_sizes=(64, 64),
            max_iter=2000,
            early_stopping=True,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown surrogate kind: {kind}")
    # Quantile-normal targets: heavy-tailed outputs (e.g. welded-beam deflection and stress)
    # are otherwise poorly fitted; on well-behaved outputs the transform changes nothing.
    return TransformedTargetRegressor(
        make_pipeline(StandardScaler(), model),
        transformer=QuantileTransformer(output_distribution="normal", n_quantiles=500),
    )


def load_problem(name: str) -> Problem:
    problem_id, kwargs = SUITE[name]
    return get_problem(problem_id, **kwargs)


def true_pareto_front(problem: Problem) -> np.ndarray:
    if problem.n_obj == 3 and "dtlz" in type(problem).__name__.lower():
        directions = get_reference_directions("das-dennis", 3, n_partitions=30)
        return problem.pareto_front(directions)
    return problem.pareto_front()


def latin_hypercube(problem: Problem, n: int, seed: int) -> np.ndarray:
    unit = qmc.LatinHypercube(d=problem.n_var, seed=seed).random(n)
    return problem.xl + unit * (problem.xu - problem.xl)


def evaluate_true(problem: Problem, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = problem.evaluate(x, return_as_dictionary=True)
    g = out.get("G")
    g = np.zeros((len(x), 0)) if g is None or problem.n_ieq_constr == 0 else np.atleast_2d(g)
    return np.atleast_2d(out["F"]), g


class SurrogateBundle:
    """One fitted surrogate per objective and per inequality constraint."""

    def __init__(self, kind: str, x: np.ndarray, f: np.ndarray, g: np.ndarray, seed: int):
        self.objective_models = [
            clone(make_surrogate(kind, seed)).fit(x, f[:, i]) for i in range(f.shape[1])
        ]
        self.constraint_models = [
            clone(make_surrogate(kind, seed)).fit(x, g[:, i]) for i in range(g.shape[1])
        ]

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = np.column_stack([model.predict(x) for model in self.objective_models])
        if not self.constraint_models:
            return f, np.zeros((len(x), 0))
        return f, np.column_stack([model.predict(x) for model in self.constraint_models])


class SurrogateProblem(Problem):
    """The problem the algorithms actually see: surrogate objectives and constraints."""

    def __init__(self, surrogates: SurrogateBundle, xl, xu, n_obj: int, n_constr: int):
        super().__init__(n_var=len(xl), n_obj=n_obj, n_ieq_constr=n_constr, xl=xl, xu=xu)
        self.surrogates = surrogates

    def _evaluate(self, x, out, *args, **kwargs):
        f, g = self.surrogates.predict(x)
        out["F"] = f
        if self.n_ieq_constr:
            out["G"] = g


@dataclass
class Replicate:
    """Everything built once per (problem, seed) and shared by all strategies and algorithms."""

    problem_name: str
    seed: int
    problem: Problem
    surrogates: SurrogateBundle
    surrogate_r2: dict[str, float]
    pool_x: np.ndarray
    centroid_cluster_x: np.ndarray
    cluster_x: np.ndarray
    elite_x: np.ndarray
    elite_clusters: list[np.ndarray]
    cluster_info: dict = field(default_factory=dict)


def build_replicate(
    problem_name: str,
    seed: int,
    n_train: int = 2000,
    n_pool: int = 50000,
    surrogate: str = "hgb",
    k_values: Sequence[int] = range(2, 7),
    elite_size: int = 100,
    elite_fraction: float = 0.1,
) -> Replicate:
    """Sample data, train surrogates, predict a candidate pool and cluster it two ways.

    KMeans on the whole pool (inputs + predicted objectives, k by silhouette); two rules pick the
    best cluster from it:
    - centroid rule: each predicted objective is min-max normalised over the pool and averaged
      per cluster; the cluster with the lowest mean over objectives wins. On constrained problems
      the cluster's predicted-infeasible fraction is added as a penalty.
    - Pareto-density rule: the cluster with the largest fraction of its own points on the
      predicted Pareto front of the pool.
    Elite clusters: the top *elite_fraction* of the pool by predicted rank, clustered into its
    distinct promising regions, so a start population can cover every region.
    """
    problem = load_problem(problem_name)

    x = latin_hypercube(problem, n_train, seed)
    f, g = evaluate_true(problem, x)
    split = int(0.8 * n_train)
    surrogates = SurrogateBundle(surrogate, x[:split], f[:split], g[:split], seed)
    f_test, g_test = surrogates.predict(x[split:])
    r2 = {f"f{i + 1}": float(r2_score(f[split:, i], f_test[:, i])) for i in range(f.shape[1])}
    r2.update({f"g{i + 1}": float(r2_score(g[split:, i], g_test[:, i])) for i in range(g.shape[1])})
    surrogates = SurrogateBundle(surrogate, x, f, g, seed)

    pool_x = latin_hypercube(problem, n_pool, seed + 10_000)
    pool_f, pool_g = surrogates.predict(pool_x)
    violation = np.clip(pool_g, 0, None).sum(axis=1) if pool_g.shape[1] else np.zeros(len(pool_x))
    feasible = violation <= 0

    features = np.column_stack([pool_x, pool_f] + ([violation] if pool_g.shape[1] else []))
    scaled = StandardScaler().fit_transform(features)
    labels, k, silhouette = _cluster(scaled, k_values, seed)

    sizes = np.bincount(labels, minlength=k)
    centroid_scores = _centroid_scores(pool_f, feasible, labels, k, pool_g.shape[1] > 0)
    centroid_best = int(np.argmin(centroid_scores))

    # Pareto-density rule: fraction of each cluster's own points on the predicted Pareto front.
    candidates = np.flatnonzero(feasible) if feasible.any() else np.argsort(violation)[:elite_size]
    front = candidates[NonDominatedSorting().do(pool_f[candidates], only_non_dominated_front=True)]
    pareto_fraction = np.bincount(labels[front], minlength=k) / sizes
    best = int(np.argmax(pareto_fraction))

    ranked = _rank_pool(pool_f, violation)
    elite = ranked[: max(elite_size, int(elite_fraction * n_pool))]
    elite_features = np.column_stack([pool_x[elite], pool_f[elite]])
    elite_labels, elite_k, elite_silhouette = _cluster(
        StandardScaler().fit_transform(elite_features), range(2, 9), seed
    )
    return Replicate(
        problem_name=problem_name,
        seed=seed,
        problem=problem,
        surrogates=surrogates,
        surrogate_r2=r2,
        pool_x=pool_x,
        centroid_cluster_x=pool_x[labels == centroid_best],
        cluster_x=pool_x[labels == best],
        elite_x=pool_x[ranked[:elite_size]],
        elite_clusters=[pool_x[elite][elite_labels == label] for label in range(elite_k)],
        cluster_info={
            "elite_k": elite_k,
            "elite_silhouette": elite_silhouette,
            "k": k,
            "silhouette": silhouette,
            "centroid_best_cluster": centroid_best,
            "centroid_best_cluster_size": int(sizes[centroid_best]),
            "centroid_best_cluster_score": float(centroid_scores[centroid_best]),
            "centroid_best_cluster_pareto_fraction": float(pareto_fraction[centroid_best]),
            "best_cluster": best,
            "best_cluster_size": int(sizes[best]),
            "best_cluster_pareto_fraction": float(pareto_fraction[best]),
            "same_best_cluster": centroid_best == best,
            "pool_feasible_fraction": float(feasible.mean()),
        },
    )


def _cluster(
    scaled: np.ndarray, k_values: Sequence[int], seed: int
) -> tuple[np.ndarray, int, float]:
    """KMeans with k chosen by silhouette on a fixed subsample."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(scaled), size=min(5000, len(scaled)), replace=False)
    best = None
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaled)
        # A tiny cluster can be missing from the subsample; such a k cannot be scored.
        if len(np.unique(model.labels_[sample])) < 2:
            continue
        score = silhouette_score(scaled[sample], model.labels_[sample])
        if best is None or score > best[2]:
            best = (model.labels_, k, float(score))
    if best is None:
        model = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(scaled)
        best = (model.labels_, 2, float("nan"))
    return best


def _centroid_scores(
    pool_f: np.ndarray, feasible: np.ndarray, labels: np.ndarray, k: int, constrained: bool
) -> np.ndarray:
    """Per-cluster mean of the pool-normalised predicted objectives (lower is better)."""
    low, high = pool_f.min(axis=0), pool_f.max(axis=0)
    normalised = (pool_f - low) / np.where(high > low, high - low, 1.0)
    sizes = np.bincount(labels, minlength=k)
    means = np.column_stack(
        [np.bincount(labels, weights=normalised[:, i], minlength=k) for i in range(pool_f.shape[1])]
    ) / sizes[:, None]
    scores = means.mean(axis=1)
    if constrained:
        scores = scores + np.bincount(labels, weights=~feasible, minlength=k) / sizes
    return scores


def _rank_pool(pool_f: np.ndarray, violation: np.ndarray) -> np.ndarray:
    """Indices of the pool ordered feasible-first, then by non-dominated rank, then violation."""
    feasible = np.flatnonzero(violation <= 0)
    infeasible = np.flatnonzero(violation > 0)
    order = []
    if len(feasible):
        fronts = NonDominatedSorting().do(pool_f[feasible])
        order.extend(feasible[np.concatenate(fronts)])
    order.extend(infeasible[np.argsort(violation[infeasible])])
    return np.asarray(order)


def start_population(replicate: Replicate, strategy: str, pop_size: int, seed: int):
    """Bounds and initial population for one start strategy."""
    problem = replicate.problem
    rng = np.random.default_rng(seed)
    xl, xu = problem.xl.astype(float), problem.xu.astype(float)

    if strategy == "Random start":
        return xl, xu, xl + rng.random((pop_size, problem.n_var)) * (xu - xl)
    if strategy == "Surrogate-elite start":
        return xl, xu, _take(replicate.elite_x, pop_size, rng, xl, xu)
    if strategy == "Best-cluster start":
        return xl, xu, _take(replicate.cluster_x, pop_size, rng, xl, xu)
    if strategy == "Elite-cluster start":
        # Equal share from every promising region, so small regions are not crowded out.
        clusters = replicate.elite_clusters
        shares = np.full(len(clusters), pop_size // len(clusters))
        shares[: pop_size % len(clusters)] += 1
        parts = [_take(rows, n, rng, xl, xu) for rows, n in zip(clusters, shares) if n]
        return xl, xu, np.vstack(parts)
    if strategy in ("Cluster box P10-P90", "Cluster-guided start"):
        low, high = percentile_box(replicate.centroid_cluster_x, xl, xu)
        x0 = low + rng.random((pop_size, problem.n_var)) * (high - low)
        # Box: the search is restricted to it. Guided: only the start is, the search is global.
        return (low, high, x0) if strategy == "Cluster box P10-P90" else (xl, xu, x0)
    raise ValueError(f"Unknown strategy: {strategy}")


def percentile_box(rows: np.ndarray, xl, xu, low_q: float = 0.1, high_q: float = 0.9):
    """P10-P90 bounds of a cluster, never thinner than a tiny fraction of the domain."""
    low = np.quantile(rows, low_q, axis=0)
    high = np.maximum(np.quantile(rows, high_q, axis=0), low + 1e-6 * (xu - xl))
    return low, np.minimum(high, xu)


def _take(rows: np.ndarray, n: int, rng, xl, xu) -> np.ndarray:
    """n distinct rows if possible; otherwise resample with a small jitter."""
    if len(rows) >= n:
        return rows[rng.choice(len(rows), size=n, replace=False)]
    picked = rows[rng.choice(len(rows), size=n, replace=True)]
    jitter = rng.normal(scale=0.01, size=picked.shape) * (xu - xl)
    return np.clip(picked + jitter, xl, xu)


def make_algorithm(name: str, n_obj: int, x0: np.ndarray):
    # One reference direction per individual: C-TAEA never terminates its archive update
    # when the population is smaller than the reference set.
    ref_dirs = reference_directions(n_obj, len(x0))
    if name == "NSGA-II":
        return NSGA2(pop_size=len(x0), sampling=x0, eliminate_duplicates=True)
    if name == "NSGA-III":
        return NSGA3(ref_dirs=ref_dirs, pop_size=len(x0), sampling=x0)
    if name == "MOEA/D":
        return MOEAD(ref_dirs=ref_dirs, n_neighbors=15, prob_neighbor_mating=0.7, sampling=x0)
    if name == "C-TAEA":
        return CTAEA(ref_dirs=ref_dirs, sampling=x0)
    if name == "SMS-EMOA":
        return SMSEMOA(pop_size=len(x0), sampling=x0)
    if name == "AGE-MOEA":
        return AGEMOEA(pop_size=len(x0), sampling=x0)
    raise ValueError(f"Unknown algorithm: {name}")


def reference_directions(n_obj: int, n_points: int | None = None) -> np.ndarray:
    """Das-Dennis directions (100 for 2 objectives, 91 for 3) or exactly *n_points* of them."""
    if n_points is None:
        n_points = 100 if n_obj == 2 else 91
    if n_obj == 2:
        return get_reference_directions("das-dennis", 2, n_partitions=n_points - 1)
    if n_obj == 3 and n_points == 91:
        return get_reference_directions("das-dennis", 3, n_partitions=12)
    return get_reference_directions("energy", n_obj, n_points, seed=1)


def algorithms_for(problem: Problem) -> list[str]:
    """MOEA/D has no constraint handling in pymoo; C-TAEA is built for constrained problems."""
    names = ["NSGA-II", "NSGA-III"]
    names.append("C-TAEA" if problem.n_ieq_constr else "MOEA/D")
    return names + ["SMS-EMOA", "AGE-MOEA"]


class _PopulationHistory(Callback):
    def __init__(self):
        super().__init__()
        self.populations: list[np.ndarray] = []

    def notify(self, algorithm):
        self.populations.append(algorithm.pop.get("X").copy())


class TrueScorer:
    """Hypervolume and IGD+ on the true problem, normalised by the true Pareto front."""

    def __init__(self, problem: Problem):
        self.problem = problem
        front = true_pareto_front(problem)
        self.ideal, self.nadir = front.min(axis=0), front.max(axis=0)
        self.scale = np.where(self.nadir - self.ideal > 0, self.nadir - self.ideal, 1.0)
        self.hv = HV(ref_point=np.full(problem.n_obj, 1.1))
        self.igd = IGDPlus((front - self.ideal) / self.scale)

    def front(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """Normalised true feasible non-dominated objectives, and the true feasible fraction."""
        f, g = evaluate_true(self.problem, x)
        feasible = (g <= 0).all(axis=1) if g.shape[1] else np.ones(len(x), dtype=bool)
        if not feasible.any():
            return np.empty((0, self.problem.n_obj)), 0.0
        points = (f[feasible] - self.ideal) / self.scale
        points = points[NonDominatedSorting().do(points, only_non_dominated_front=True)]
        return points, float(feasible.mean())

    def hypervolume(self, points: np.ndarray) -> float:
        return float(self.hv(points)) if len(points) else 0.0

    def igd_plus(self, points: np.ndarray) -> float:
        return float(self.igd(points)) if len(points) else np.nan


def run_replicate(
    problem_name: str,
    seed: int,
    pop_size_2obj: int = 100,
    n_gen: int = 50,
    surrogate: str = "hgb",
    n_train: int = 2000,
    n_pool: int = 50000,
    strategies: Sequence[str] = STRATEGIES,
) -> tuple[list[dict], list[dict], dict]:
    """All strategies and algorithms for one (problem, seed). Returns run rows, curve rows, info."""
    replicate = build_replicate(
        problem_name, seed, n_train=n_train, n_pool=n_pool, surrogate=surrogate
    )
    problem = replicate.problem
    scorer = TrueScorer(problem)
    pop_size = pop_size_2obj if problem.n_obj == 2 else len(reference_directions(problem.n_obj))
    assert len(reference_directions(problem.n_obj, pop_size)) == pop_size

    runs, curves = [], []
    for algorithm_name in algorithms_for(problem):
        for strategy in strategies:
            xl, xu, x0 = start_population(replicate, strategy, pop_size, seed)
            surrogate_problem = SurrogateProblem(
                replicate.surrogates, xl, xu, problem.n_obj, problem.n_ieq_constr
            )
            history = _PopulationHistory()
            result = minimize(
                surrogate_problem,
                make_algorithm(algorithm_name, problem.n_obj, x0),
                termination=("n_gen", n_gen),
                seed=seed,
                callback=history,
                verbose=False,
            )

            curve = [scorer.hypervolume(scorer.front(x)[0]) for x in history.populations]
            final_points, feasible_fraction = scorer.front(result.pop.get("X"))
            final_hv = scorer.hypervolume(final_points)
            reached = [i for i, value in enumerate(curve, start=1) if value >= 0.95 * final_hv]
            runs.append(
                {
                    "problem": problem_name,
                    "algorithm": algorithm_name,
                    "strategy": strategy,
                    "seed": seed,
                    "hypervolume": final_hv,
                    "igd_plus": scorer.igd_plus(final_points),
                    "true_feasible_fraction": feasible_fraction,
                    "hv_at_gen_5": curve[4] if len(curve) > 4 else np.nan,
                    "hv_at_gen_10": curve[9] if len(curve) > 9 else np.nan,
                    "gen_to_95pct_hv": reached[0] if final_hv > 0 and reached else np.nan,
                }
            )
            curves.extend(
                {
                    "problem": problem_name,
                    "algorithm": algorithm_name,
                    "strategy": strategy,
                    "seed": seed,
                    "generation": generation,
                    "hypervolume": value,
                }
                for generation, value in enumerate(curve, start=1)
            )

    info = {"problem": problem_name, "seed": seed, **replicate.cluster_info}
    info.update({f"r2_{key}": value for key, value in replicate.surrogate_r2.items()})
    return runs, curves, info


def _safe_replicate(problem: str, seed: int, kwargs: dict):
    """One failing replicate is recorded instead of discarding the whole suite."""
    try:
        return run_replicate(problem, seed, **kwargs)
    except Exception as error:  # noqa: BLE001 - reported in the replicate table
        return [], [], {"problem": problem, "seed": seed, "error": repr(error)}


def run_suite(
    problems: Sequence[str] = tuple(SUITE),
    seeds: Sequence[int] = range(10),
    n_jobs: int = -1,
    progress: Callable[[str], None] = print,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run every (problem, seed) replicate in parallel. Returns (runs, curves, replicate info)."""
    from joblib import Parallel, delayed

    tasks = [(problem, seed) for problem in problems for seed in seeds]
    results = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_safe_replicate)(problem, seed, kwargs) for problem, seed in tasks
    )
    runs = [row for result in results for row in result[0]]
    curves = [row for result in results for row in result[1]]
    info = [result[2] for result in results]
    failed = [row for row in info if "error" in row]
    progress(
        f"Finished {len(tasks)} replicates, {len(runs)} optimisation runs, {len(failed)} failed."
    )
    return pd.DataFrame(runs), pd.DataFrame(curves), pd.DataFrame(info)


def summarize_suite(
    runs: pd.DataFrame, baseline: str = "Random start"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean/std per (problem, algorithm, strategy) and Mann-Whitney tests against *baseline*.

    The significance table marks each comparison as win (+), loss (-) or tie (=) at p < 0.05,
    the usual reporting format in evolutionary-computation benchmarks.
    """
    metrics = [
        "hypervolume",
        "igd_plus",
        "hv_at_gen_5",
        "hv_at_gen_10",
        "gen_to_95pct_hv",
        "true_feasible_fraction",
    ]
    summary = runs.groupby(["problem", "algorithm", "strategy"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    higher_is_better = {
        "hypervolume": True,
        "hv_at_gen_5": True,
        "hv_at_gen_10": True,
        "igd_plus": False,
    }
    rows = []
    for (problem, algorithm), group in runs.groupby(["problem", "algorithm"]):
        reference = group[group["strategy"] == baseline]
        for strategy, candidate in group.groupby("strategy"):
            if strategy == baseline:
                continue
            for metric, larger in higher_is_better.items():
                a, b = candidate[metric].dropna(), reference[metric].dropna()
                if (
                    len(a) < 2
                    or len(b) < 2
                    or (np.allclose(a, a.iloc[0]) and np.allclose(b, a.iloc[0]))
                ):
                    p_value, verdict = np.nan, "="
                else:
                    p_value = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
                    better = a.median() > b.median() if larger else a.median() < b.median()
                    verdict = ("+" if better else "-") if p_value < 0.05 else "="
                rows.append(
                    {
                        "problem": problem,
                        "algorithm": algorithm,
                        "strategy": strategy,
                        "metric": metric,
                        "median": float(a.median()) if len(a) else np.nan,
                        "baseline_median": float(b.median()) if len(b) else np.nan,
                        "p_value": p_value,
                        "verdict": verdict,
                    }
                )
    return summary.reset_index(), pd.DataFrame(rows)


def win_tie_loss(significance: pd.DataFrame) -> pd.DataFrame:
    """Count of +/=/- per strategy and metric over all problems and algorithms."""
    counts = significance.pivot_table(
        index=["strategy", "metric"],
        columns="verdict",
        values="problem",
        aggfunc="count",
        fill_value=0,
    )
    for column in ["+", "=", "-"]:
        if column not in counts:
            counts[column] = 0
    return (
        counts[["+", "=", "-"]]
        .rename(columns={"+": "wins", "=": "ties", "-": "losses"})
        .reset_index()
    )
