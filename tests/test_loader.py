"""Tests for the data loader module."""

import pytest

from client_segmentation.data.loader import DATASET_FILES, load_datasets


def test_missing_files_raises(tmp_path):
    """load_datasets raises FileNotFoundError for missing CSVs."""
    with pytest.raises(FileNotFoundError, match="Missing dataset files"):
        load_datasets(tmp_path)


def test_load_datasets_success(tmp_path):
    """All datasets are loaded when CSV files exist."""
    for fname in DATASET_FILES:
        (tmp_path / fname).write_text("col_a,col_b\n1,2\n")

    datasets = load_datasets(tmp_path)
    assert len(datasets) == 9
    assert set(datasets.keys()) == {
        "customers",
        "geolocation",
        "order_items",
        "order_payments",
        "order_reviews",
        "orders",
        "products",
        "sellers",
        "product_category_translation",
    }
    for name, df in datasets.items():
        assert len(df) == 1, f"{name} should have 1 row"
