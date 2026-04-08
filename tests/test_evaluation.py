"""Tests for the evaluation module."""

import numpy as np

from client_segmentation.models.clustering import segment_customers
from client_segmentation.models.evaluation import (
    build_cluster_profiles,
    compute_silhouette,
)


def test_compute_silhouette(clustering_df):
    result = segment_customers(clustering_df, n_clusters=3)
    sil = compute_silhouette(result.scaled_data, result.labels)
    assert -1 <= sil <= 1


def test_build_cluster_profiles(clustering_df):
    result = segment_customers(clustering_df, n_clusters=3)
    profiles = build_cluster_profiles(clustering_df, result.labels)
    assert len(profiles) == 3
    assert "effectif_pct" in profiles.columns
    assert np.isclose(profiles["effectif_pct"].sum(), 100.0)
