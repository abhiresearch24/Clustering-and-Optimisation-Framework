"""Run the clustering-guided optimisation benchmark suite on standard test problems."""

from clustering_optimization_framework.runtime import limit_blas_threads

# One BLAS thread per worker: fits and replicates run in parallel processes.
limit_blas_threads()

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from clustering_optimization_framework.benchmark_suite import (  # noqa: E402
    STRATEGIES,
    SUITE,
    run_suite,
    summarize_suite,
    win_tie_loss,
)
from clustering_optimization_framework.config import OUTPUT_DIR  # noqa: E402
from clustering_optimization_framework.data import save_dataframe  # noqa: E402
from clustering_optimization_framework.visualization import save_figure  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", nargs="+", default=list(SUITE), choices=list(SUITE))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n-gen", type=int, default=50)
    parser.add_argument(
        "--pop-size", type=int, default=100, help="Population for 2-objective problems."
    )
    parser.add_argument(
        "--n-train", type=int, default=2000, help="True evaluations used for training."
    )
    parser.add_argument(
        "--n-pool", type=int, default=50000, help="Candidate pool predicted and clustered."
    )
    parser.add_argument("--surrogate", choices=["hgb", "gpr", "mlp"], default="hgb")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "benchmarks")
    parser.add_argument("--plots", action="store_true")
    return parser.parse_args()


def plot_convergence(curves, problem: str, algorithm: str):
    subset = curves[(curves["problem"] == problem) & (curves["algorithm"] == algorithm)]
    stats = subset.groupby(["strategy", "generation"])["hypervolume"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for strategy in STRATEGIES:
        if strategy not in stats.index.get_level_values(0):
            continue
        group = stats.loc[strategy]
        ax.plot(group.index, group["mean"], label=strategy)
        ax.fill_between(
            group.index, group["mean"] - group["std"], group["mean"] + group["std"], alpha=0.15
        )
    ax.set_title(f"{problem} - {algorithm}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("True hypervolume (normalised)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    return fig


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    runs, curves, replicates = run_suite(
        problems=args.problems,
        seeds=range(args.seeds),
        n_jobs=args.n_jobs,
        pop_size_2obj=args.pop_size,
        n_gen=args.n_gen,
        surrogate=args.surrogate,
        n_train=args.n_train,
        n_pool=args.n_pool,
    )
    summary, significance = summarize_suite(runs)
    counts = win_tie_loss(significance)

    save_dataframe(runs, args.output_dir / "runs.csv")
    save_dataframe(curves, args.output_dir / "convergence.csv")
    save_dataframe(replicates, args.output_dir / "replicates.csv")
    save_dataframe(summary, args.output_dir / "summary.csv")
    save_dataframe(significance, args.output_dir / "significance.csv")
    save_dataframe(counts, args.output_dir / "win_tie_loss.csv")

    if args.plots:
        for (problem, algorithm), _ in curves.groupby(["problem", "algorithm"]):
            slug = f"{problem}_{algorithm}".replace(" ", "_").replace("/", "")
            save_figure(
                plot_convergence(curves, problem, algorithm), args.output_dir / f"hv_{slug}.png"
            )

    print(counts.to_string(index=False))
    print(f"Done in {time.perf_counter() - start:.0f}s. Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
