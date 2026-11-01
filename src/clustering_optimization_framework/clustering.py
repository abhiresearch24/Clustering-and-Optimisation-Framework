"""Clustering and cluster-derived constraint helpers."""

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


@dataclass
class ClusterResult:
    """Outputs from KMeans clustering and constraint summarisation."""

    data: pd.DataFrame
    scaled_data: pd.DataFrame
    model: KMeans
    scaler: StandardScaler
    constraint_ranges: pd.DataFrame
    constraint_ranges_scaled: pd.DataFrame


def fit_kmeans_constraints(
    features: pd.DataFrame,
    n_clusters: int = 3,
    random_state: int = 42,
) -> ClusterResult:
    """Fit KMeans and calculate centroid/min/max ranges in original and scaled space."""
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = model.fit_predict(features_scaled)

    data = features.copy()
    data["Cluster"] = labels
    scaled_data = pd.DataFrame(features_scaled, columns=features.columns, index=features.index)
    scaled_data["Cluster"] = labels

    centroids = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=features.columns)
    centroids_scaled = pd.DataFrame(model.cluster_centers_, columns=features.columns)

    return ClusterResult(
        data=data,
        scaled_data=scaled_data,
        model=model,
        scaler=scaler,
        constraint_ranges=_build_constraint_ranges(data, centroids),
        constraint_ranges_scaled=_build_constraint_ranges(scaled_data, centroids_scaled),
    )


def _build_constraint_ranges(clustered_df: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    """Combine cluster centroids with min and max values."""
    max_values = clustered_df.groupby("Cluster").max().reset_index()
    min_values = clustered_df.groupby("Cluster").min().reset_index()

    min_columns = [column for column in min_values.columns if column != "Cluster"]
    min_values = min_values.rename(columns={column: f"{column}_min" for column in min_columns})

    ranges = centroids.copy()
    ranges["Cluster"] = range(len(centroids))
    ranges = pd.merge(ranges, max_values, on="Cluster", suffixes=("_centroid", "_max"))
    return pd.merge(ranges, min_values, on="Cluster")


def flatten_constraint_ranges(constraint_ranges: pd.DataFrame, cluster: int | None = None) -> pd.DataFrame:
    """Convert wide centroid/min/max columns into one row per cluster and feature."""
    rows = []
    clusters = constraint_ranges["Cluster"].tolist()

    feature_names = [
        column.removesuffix("_centroid")
        for column in constraint_ranges.columns
        if column.endswith("_centroid")
    ]

    for feature in feature_names:
        for row_index, cluster_id in enumerate(clusters):
            rows.append(
                {
                    "Cluster": cluster_id,
                    "Feature": feature,
                    "Range_1(c-max)": (
                        constraint_ranges.loc[row_index, f"{feature}_centroid"],
                        constraint_ranges.loc[row_index, f"{feature}_max"],
                    ),
                    "Range_2(min-c)": (
                        constraint_ranges.loc[row_index, f"{feature}_min"],
                        constraint_ranges.loc[row_index, f"{feature}_centroid"],
                    ),
                    "Range_3(min-max)": (
                        constraint_ranges.loc[row_index, f"{feature}_min"],
                        constraint_ranges.loc[row_index, f"{feature}_max"],
                    ),
                }
            )

    ranges = pd.DataFrame(rows)
    if cluster is not None:
        return ranges[ranges["Cluster"] == cluster].reset_index(drop=True)
    return ranges


def membership_margin(
    result: ClusterResult,
    points: pd.DataFrame,
    cluster: int,
) -> np.ndarray:
    """Distance to the selected centroid minus distance to the nearest other centroid.

    Computed in the clustering scaler space. A value <= 0 means KMeans assigns the point to
    *cluster*, so it can be used directly as a pymoo inequality constraint.
    """
    scaled = result.scaler.transform(points[list(result.scaler.feature_names_in_)])
    distances = np.linalg.norm(scaled[:, None, :] - result.model.cluster_centers_[None], axis=2)
    others = np.delete(distances, cluster, axis=1)
    return distances[:, cluster] - others.min(axis=1)


def evaluate_cluster_counts(
    features: pd.DataFrame,
    k_values: Iterable[int] = range(2, 11),
    sample_size: int = 20000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Score KMeans for several k with inertia, silhouette, Davies-Bouldin and Calinski-Harabasz.

    KMeans is fitted on all rows; the pairwise-distance metrics use a fixed random subsample.
    """
    scaled = StandardScaler().fit_transform(features)
    rng = np.random.default_rng(random_state)
    sample = rng.choice(len(scaled), size=min(sample_size, len(scaled)), replace=False)
    rows = []

    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(scaled)
        labels = model.labels_[sample]
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(scaled[sample], labels)),
                "davies_bouldin": float(davies_bouldin_score(scaled[sample], labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled[sample], labels)),
            }
        )

    return pd.DataFrame(rows)


def cluster_stability(
    features: pd.DataFrame,
    n_clusters: int,
    seeds: Iterable[int] = range(10),
    bootstrap_fraction: float = 0.8,
) -> pd.DataFrame:
    """Pairwise adjusted Rand index between KMeans runs on bootstrap subsamples.

    Each run sees a different random subsample and seed; labels are compared on all rows.
    Mean ARI close to 1 means the cluster structure is reproducible, not a seed artefact.
    """
    scaled = StandardScaler().fit_transform(features)
    labelings = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        subset = rng.choice(len(scaled), size=int(bootstrap_fraction * len(scaled)), replace=False)
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(scaled[subset])
        labelings.append((seed, model.predict(scaled)))

    rows = [
        {"seed_a": seed_a, "seed_b": seed_b, "ari": float(adjusted_rand_score(a, b))}
        for (seed_a, a), (seed_b, b) in combinations(labelings, 2)
    ]
    return pd.DataFrame(rows)
