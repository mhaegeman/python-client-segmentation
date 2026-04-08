"""Evaluate clustering quality and temporal stability."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


def compute_silhouette(data: np.ndarray, labels: np.ndarray) -> float:
    """Return the mean silhouette coefficient for the given clustering."""
    return float(silhouette_score(data, labels))


def build_cluster_profiles(
    df: pd.DataFrame, labels: np.ndarray
) -> pd.DataFrame:
    """Summarise each cluster by its average feature values and size share.

    Parameters
    ----------
    df : pd.DataFrame
        The (unscaled) customer feature DataFrame used for clustering.
    labels : np.ndarray
        Cluster assignments for each row of *df*.

    Returns
    -------
    pd.DataFrame
        One row per cluster with mean feature values and percentage of
        total customers.
    """
    working = df.dropna().copy()
    working["cluster"] = labels

    feature_map = {
        "avg_orders_price": "avg_order_price",
        "avg_review_score": "avg_review_score",
        "payment_installments": "avg_payment_installments",
        "cat_score": "avg_category_score",
        "last_order": "avg_days_last_order",
    }

    available = {k: v for k, v in feature_map.items() if k in working.columns}
    profiles = working.groupby("cluster")[list(available.keys())].mean()
    profiles = profiles.rename(columns=available)

    counts = working["cluster"].value_counts().sort_index()
    profiles["effectif_pct"] = (counts / counts.sum() * 100).values

    return profiles.reset_index()


TIME_WINDOWS_DAYS = {
    "3_months": 91,
    "6_months": 182,
    "9_months": 273,
    "12_months": 365,
    "15_months": 456,
    "18_months": 547,
}


def evaluate_temporal_stability(
    df: pd.DataFrame,
    clustering_model,
    scaler: StandardScaler,
    feature_cols: list[str] | None = None,
    time_col: str = "last_order",
) -> pd.DataFrame:
    """Measure how stable the clustering is across different historical windows.

    For each time window, subsets the data to customers whose last order
    falls within the window, re-scales with the provided scaler, and
    compares the predicted labels against the original labels using the
    Adjusted Rand Index and Adjusted Mutual Information.

    Returns a DataFrame with one row per metric and one column per window.
    """
    working = df.dropna().copy()
    if feature_cols is None:
        feature_cols = [c for c in working.columns if c != "cluster"]

    results: dict[str, list[float]] = {"metric": ["Adjusted Rand Index", "Adjusted Mutual Information"]}

    for window_name, max_days in TIME_WINDOWS_DAYS.items():
        subset = working.loc[working[time_col] <= max_days]
        if len(subset) < 2:
            results[window_name] = [np.nan, np.nan]
            continue

        scaled = scaler.fit_transform(subset[feature_cols])
        predicted = clustering_model.predict(scaled)

        ari = adjusted_rand_score(subset["cluster"], predicted)
        ami = adjusted_mutual_info_score(subset["cluster"], predicted)
        results[window_name] = [ari, ami]

    # Full dataset (reference)
    results["full"] = [1.0, 1.0]

    return pd.DataFrame(results)
