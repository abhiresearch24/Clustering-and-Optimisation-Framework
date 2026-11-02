"""Plotting helpers for clustering and Pareto analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_pareto_front(
    df: pd.DataFrame,
    collision_column: str = "Collision Efficiency(Maximised)",
    rebound_column: str = "Rebound(Minimised)",
    color_column: str | None = None,
):
    """Create a Pareto-front scatter plot."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x=collision_column,
        y=rebound_column,
        hue=color_column,
        edgecolor="black",
        linewidth=0.5,
        ax=ax,
    )
    ax.set_xlabel("Collision Efficiency (maximised)")
    ax.set_ylabel("Rebound (minimised)")
    ax.grid(True, alpha=0.25)
    return fig


def plot_cluster_diagnostics(scores: pd.DataFrame):
    """Elbow, silhouette, Davies-Bouldin and Calinski-Harabasz scores against k."""
    panels = [
        ("inertia", "Inertia (elbow)"),
        ("silhouette", "Silhouette (higher is better)"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)"),
        ("calinski_harabasz", "Calinski-Harabasz (higher is better)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), constrained_layout=True)
    for ax, (column, title) in zip(axes, panels):
        ax.plot(scores["k"], scores[column], marker="o", color="black")
        ax.set_title(title)
        ax.set_xlabel("Number of clusters k")
        ax.grid(True, alpha=0.25)
    return fig


def plot_hypervolume_convergence(convergence: pd.DataFrame):
    """Mean hypervolume per generation with a band of +/- one std across seeds."""
    stats = convergence.groupby(["strategy", "generation"])["hypervolume"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for strategy, group in stats.groupby(level="strategy"):
        generations = group.index.get_level_values("generation")
        ax.plot(generations, group["mean"], label=strategy)
        ax.fill_between(
            generations, group["mean"] - group["std"], group["mean"] + group["std"], alpha=0.2
        )
    ax.set_xlabel("Generation")
    ax.set_ylabel("Normalised hypervolume")
    ax.legend()
    ax.grid(True, alpha=0.25)
    return fig


def plot_strategy_fronts(
    fronts: pd.DataFrame,
    collision_column: str = "Collision Efficiency(Maximised)",
    rebound_column: str = "Rebound(Minimised)",
):
    """Overlay the Pareto fronts of every ablation strategy (all seeds)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(
        data=fronts,
        x=collision_column,
        y=rebound_column,
        hue="strategy",
        s=14,
        alpha=0.7,
        linewidth=0,
        ax=ax,
    )
    ax.set_xlabel("Collision Efficiency (maximised)")
    ax.set_ylabel("Rebound (minimised)")
    ax.grid(True, alpha=0.25)
    return fig


def plot_per_size_optimum(best_by_space: dict[str, pd.DataFrame], size_column: str, target: str):
    """Best value of *target* reached at each particle size, one line per search space."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, best in best_by_space.items():
        ax.plot(best.index, best[target], marker="o", label=name.replace("_", " "))
    ax.set_xlabel(size_column)
    ax.set_ylabel(f"Best {target}")
    ax.legend()
    ax.grid(True, alpha=0.25)
    return fig


def plot_parity(y_true, y_pred, title: str):
    """Out-of-fold predicted vs actual values."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(y_true, y_pred, s=8, alpha=0.5, color="dodgerblue")
    low, high = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([low, high], [low, high], "k--", lw=1.2)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted (out-of-fold)")
    ax.set_title(title)
    return fig


def save_figure(fig, path: str | Path, dpi: int = 300) -> Path:
    """Save a Matplotlib figure and create parent directories as needed."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path
