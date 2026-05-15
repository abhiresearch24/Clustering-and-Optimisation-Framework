"""Clustering and cluster-derived constraint helpers."""

from dataclasses import dataclass

import pandas as pd
from sklearn.cluster import KMeans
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

    model = KMeans(n_clusters=n_clusters, random_state=random_state)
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
