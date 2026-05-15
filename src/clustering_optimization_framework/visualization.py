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


def save_figure(fig, path: str | Path, dpi: int = 300) -> Path:
    """Save a Matplotlib figure and create parent directories as needed."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return output_path
