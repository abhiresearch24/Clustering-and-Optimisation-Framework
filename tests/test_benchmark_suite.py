import numpy as np
import pytest

from clustering_optimization_framework.benchmark_suite import (
    STRATEGIES,
    TrueScorer,
    _centroid_scores,
    build_replicate,
    load_problem,
    run_replicate,
    start_population,
    summarize_suite,
    win_tie_loss,
)


@pytest.fixture(scope="module")
def replicate():
    return build_replicate("ZDT3", seed=0, n_train=400, n_pool=3000)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_start_strategy_stays_inside_its_bounds(replicate, strategy):
    xl, xu, x0 = start_population(replicate, strategy, pop_size=40, seed=1)
    problem = replicate.problem

    assert x0.shape == (40, problem.n_var)
    assert (x0 >= xl - 1e-12).all() and (x0 <= xu + 1e-12).all()
    assert (xl >= problem.xl - 1e-12).all() and (xu <= problem.xu + 1e-12).all()


def test_elite_cluster_start_draws_from_every_region(replicate):
    _, _, x0 = start_population(replicate, "Elite-cluster start", pop_size=40, seed=1)

    for rows in replicate.elite_clusters:
        taken = (x0[:, None, :] == rows[None, :, :]).all(axis=2).any(axis=1).sum()
        assert taken >= 40 // len(replicate.elite_clusters) - 1


def test_centroid_rule_prefers_low_objectives_and_penalises_infeasibility():
    pool_f = np.array([[0.0, 0.0], [0.1, 0.1], [1.0, 1.0], [0.9, 0.9], [0.0, 0.1], [0.1, 0.0]])
    labels = np.array([0, 0, 1, 1, 2, 2])
    feasible = np.array([True, True, True, True, False, False])

    unconstrained = _centroid_scores(pool_f, feasible, labels, 3, constrained=False)
    constrained = _centroid_scores(pool_f, feasible, labels, 3, constrained=True)

    assert unconstrained.argmin() in (0, 2) and unconstrained[1] > unconstrained[0]
    assert constrained.argmin() == 0 and constrained[2] == pytest.approx(unconstrained[2] + 1)


def test_cluster_guided_start_searches_full_space_from_the_box(replicate):
    box_xl, box_xu, box_x0 = start_population(replicate, "Cluster box P10-P90", 40, seed=1)
    xl, xu, x0 = start_population(replicate, "Cluster-guided start", 40, seed=1)

    np.testing.assert_array_equal(xl, replicate.problem.xl)
    np.testing.assert_array_equal(xu, replicate.problem.xu)
    np.testing.assert_array_equal(x0, box_x0)
    assert (x0 >= box_xl).all() and (x0 <= box_xu).all()


def test_true_scorer_gives_full_hypervolume_on_the_true_front():
    problem = load_problem("ZDT1")
    scorer = TrueScorer(problem)
    x = np.zeros((50, problem.n_var))
    x[:, 0] = np.linspace(0, 1, 50)

    points, feasible = scorer.front(x)

    assert feasible == 1.0
    assert scorer.igd_plus(points) < 0.02
    assert scorer.hypervolume(points) > 0.85


def test_small_suite_run_produces_tables():
    runs, curves, info = run_replicate(
        "MW3", seed=0, pop_size_2obj=20, n_gen=4, n_train=300, n_pool=2000
    )
    import pandas as pd

    runs = pd.DataFrame(
        runs + run_replicate("MW3", seed=1, pop_size_2obj=20, n_gen=4, n_train=300, n_pool=2000)[0]
    )
    summary, significance = summarize_suite(runs)
    counts = win_tie_loss(significance)

    assert set(runs["algorithm"]) == {"NSGA-II", "NSGA-III", "C-TAEA", "SMS-EMOA", "AGE-MOEA"}
    assert set(runs["strategy"]) == set(STRATEGIES)
    assert runs["hypervolume"].between(0, 1.1**2).all()
    assert len(curves) == 5 * len(STRATEGIES) * 4
    assert {"wins", "ties", "losses"} <= set(counts.columns)
    assert "r2_f1" in info
