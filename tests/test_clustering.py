"""Tests for the clustering module."""

import numpy as np

from client_segmentation.models.clustering import (
    find_optimal_k,
    run_kmeans,
    run_dbscan,
    scale_features,
    segment_customers,
)


def test_scale_features(clustering_df):
    scaled, scaler = scale_features(clustering_df)
    assert scaled.shape == clustering_df.shape
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(scaled.std(axis=0, ddof=0), 1, atol=1e-10)


def test_find_optimal_k(clustering_df):
    scaled, _ = scale_features(clustering_df)
    k_range = range(2, 6)
    inertias, silhouettes = find_optimal_k(scaled, k_range=k_range)
    assert len(inertias) == 4
    assert len(silhouettes) == 4
    assert all(s > -1 for s in silhouettes)


def test_run_kmeans(clustering_df):
    scaled, _ = scale_features(clustering_df)
    model = run_kmeans(scaled, n_clusters=3)
    assert model.n_clusters == 3
    assert len(model.labels_) == len(clustering_df)
    assert set(model.labels_) == {0, 1, 2}


def test_run_dbscan(clustering_df):
    scaled, _ = scale_features(clustering_df)
    model = run_dbscan(scaled, eps=1.5, min_samples=5)
    assert hasattr(model, "labels_")
    assert len(model.labels_) == len(clustering_df)


def test_segment_customers(clustering_df):
    result = segment_customers(clustering_df, n_clusters=4)
    assert len(result.labels) == len(clustering_df)
    assert result.scaled_data.shape == clustering_df.shape
    assert result.model.n_clusters == 4
