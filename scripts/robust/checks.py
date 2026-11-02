"""Follow-up checks of the robust optimisation study (uses the cached surrogates).

fairness:    deterministic A searched in the same shrunk range as C5 / C10 ("A-s5", "A-s10"),
             so that C's objective can be separated from its range restriction.
convergence: A, B and C10 at 400 generations vs the main 150, on representative sizes.
lambda:      B, C5 and C10 at lambda in {0, 0.5, 1, 1.645, 2}, three seeds, representative sizes.

Designs are assessed exactly as in the main run (same NN, same fresh draws, same levels).
"""

from clustering_optimization_framework.runtime import limit_blas_threads

# One BLAS thread per worker: fits and replicates run in parallel processes.
limit_blas_threads()

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clustering_optimization_framework.data import save_dataframe  # noqa: E402
from clustering_optimization_framework.robust_optimization import (  # noqa: E402
    ASSESS_LEVELS,
    DEFAULT_LAMBDA,
    DEFAULT_MODELS_PATH,
    ROBUST_DIR,
    Method,
    assess,
    front_compromise,
    hypervolume_table,
    load_surrogates,
    optimise,
)
from clustering_optimization_framework.runtime import log  # noqa: E402
from clustering_optimization_framework.uncertainty import DESIGN_COLUMNS, design_bounds, load_true_data  # noqa: E402

ALL_SIZES = [0.5, 0.75, 1.0, *np.arange(1.5, 10.01, 0.5)]
REPRESENTATIVE = [0.75, 1.5, 2.5, 4.0, 6.0, 8.5, 10.0]
LAMBDAS = [0.0, 0.5, 1.0, DEFAULT_LAMBDA, 2.0]


def plan(check: str) -> tuple[list[float], list[tuple[str, Method]], int]:
    """(sizes, [(key, method)], n_gen) for one check."""
    if check == "fairness":
        return ALL_SIZES, [
            ("A-s5", Method("A", False, domain_level=0.05)),
            ("A-s10", Method("A", False, domain_level=0.10)),
        ], 150
    if check == "convergence":
        return REPRESENTATIVE, [
            ("A", Method("A", False)),
            ("B", Method("B", True)),
            ("C10", Method("C", True, 0.10)),
        ], 400
    runs = []
    for lam in LAMBDAS:
        runs += [
            (f"B lam={lam:g}", Method("B", True, 0.0, lam)),
            (f"C5 lam={lam:g}", Method("C", True, 0.05, lam)),
            (f"C10 lam={lam:g}", Method("C", True, 0.10, lam)),
        ]
    return REPRESENTATIVE, runs, 150


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["fairness", "convergence", "lambda"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--device", default="auto", help="Torch device for the NN: auto, cpu or cuda.")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS_PATH,
                        help="Surrogates cached by optimise.py.")
    args = parser.parse_args()
    out = ROBUST_DIR / "checks" / args.check
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    bounds = design_bounds(load_true_data(), DESIGN_COLUMNS)
    nn = load_surrogates(args.models, args.device)["surrogates"]["nn"]

    sizes, runs, n_gen = plan(args.check)
    frames, picks = [], []
    for d_p in sizes:
        for key, method in runs:
            for seed in range(args.seeds):
                front = optimise(nn, d_p, bounds, method, 64, 100, n_gen, seed)
                front = front.assign(key=key, lam=method.lam, seed=seed, d_p=d_p, n_gen=n_gen,
                                     design_id=np.arange(len(front)))
                scored = assess(nn, d_p, bounds, front, ASSESS_LEVELS, 256)
                frames.append(scored)
                picks.append(scored[scored["design_id"] == front_compromise(front)])
        log(f"{args.check}: d_p = {d_p:g} done")

    assessed = pd.concat(frames, ignore_index=True)
    save_dataframe(assessed, out / "fronts_assessed.csv")
    save_dataframe(pd.concat(picks, ignore_index=True), out / "compromise_designs.csv")
    save_dataframe(hypervolume_table(assessed, ["d_p", "key", "seed"]), out / "hypervolume.csv")
    log(f"done in {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
