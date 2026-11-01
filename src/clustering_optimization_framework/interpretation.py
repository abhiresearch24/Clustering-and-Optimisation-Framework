"""SHAP explanations of the trained surrogate models."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .modeling import ModelBundle


def shap_values_for_bundle(
    bundle: ModelBundle,
    data: pd.DataFrame,
    max_samples: int = 5000,
    random_state: int = 82,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact TreeSHAP values in physical-feature terms.

    Returns (per-sample SHAP values, features of the explained samples). The model sees
    scaled inputs, but scaling is a per-feature affine map, so attributions still belong
    to the original physical features.
    """
    import shap

    sample = data[bundle.feature_names]
    if len(sample) > max_samples:
        sample = sample.sample(max_samples, random_state=random_state)

    explainer = shap.TreeExplainer(bundle.model)
    values = explainer.shap_values(bundle.scaler.transform(sample))
    return pd.DataFrame(values, columns=bundle.feature_names, index=sample.index), sample


def shap_importance(shap_values: pd.DataFrame, target: str) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, largest first."""
    importance = shap_values.abs().mean().sort_values(ascending=False)
    return pd.DataFrame(
        {"target": target, "feature": importance.index, "mean_abs_shap": importance.to_numpy()}
    )


def plot_shap_summary(shap_values: pd.DataFrame, features: pd.DataFrame, title: str):
    """Beeswarm plot of SHAP values coloured by feature value."""
    import shap

    shap.summary_plot(
        shap_values.to_numpy(), features, feature_names=list(features.columns), show=False
    )
    fig = plt.gcf()
    fig.suptitle(title)
    return fig


def plot_shap_dependence(
    shap_values: pd.DataFrame, features: pd.DataFrame, feature: str, title: str
):
    """SHAP dependence of one feature, coloured by the feature it interacts with most."""
    others = [column for column in features.columns if column != feature]
    correlation = [
        abs(np.corrcoef(shap_values[feature], features[other])[0, 1])
        if features[other].std()
        else 0
        for other in others
    ]
    color_feature = others[int(np.nanargmax(correlation))] if others else feature

    fig, ax = plt.subplots(figsize=(6, 4.5))
    points = ax.scatter(
        features[feature], shap_values[feature], c=features[color_feature], s=8, cmap="viridis"
    )
    fig.colorbar(points, ax=ax, label=color_feature)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel(feature)
    ax.set_ylabel(f"SHAP value for {feature}")
    ax.set_title(title)
    return fig
