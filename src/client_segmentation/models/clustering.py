"""Customer clustering with KMeans and DBSCAN."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler


@dataclass
class ClusteringResult:
    """Container for clustering output."""

    labels: np.ndarray
    model: KMeans | DBSCAN
    scaler: StandardScaler
    scaled_data: np.ndarray


def scale_features(df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Standardise features to zero mean and unit variance."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df)
    return scaled, scaler


def find_optimal_k(
    data: np.ndarray, k_range: range | None = None
) -> tuple[list[float], list[float]]:
    """Compute inertia and silhouette scores for a range of *k* values.

    Returns
    -------
    inertias : list[float]
        Within-cluster sum of squares for each k.
    silhouettes : list[float]
        Silhouette coefficient for k >= 2 (NaN for k=1).
    """
    from sklearn.metrics import silhouette_score

    if k_range is None:
        k_range = range(2, 21)

    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(data)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(data, labels))

    return inertias, silhouettes


def run_kmeans(
    data: np.ndarray,
    n_clusters: int = 5,
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int = 42,
) -> KMeans:
    """Fit a KMeans model and return it."""
    model = KMeans(
        init="random",
        n_clusters=n_clusters,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
    )
    model.fit(data)
    return model


def run_dbscan(
    data: np.ndarray, eps: float = 0.8, min_samples: int = 10
) -> DBSCAN:
    """Fit a DBSCAN model and return it."""
    model = DBSCAN(eps=eps, min_samples=min_samples)
    model.fit(data)
    return model


def segment_customers(
    df: pd.DataFrame,
    n_clusters: int = 5,
    random_state: int = 42,
) -> ClusteringResult:
    """End-to-end clustering: scale features, fit KMeans, return results."""
    clean = df.dropna()
    scaled, scaler = scale_features(clean)
    model = run_kmeans(scaled, n_clusters=n_clusters, random_state=random_state)
    return ClusteringResult(
        labels=model.labels_,
        model=model,
        scaler=scaler,
        scaled_data=scaled,
    )
