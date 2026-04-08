"""Shared fixtures for the test suite.

All fixtures produce small synthetic DataFrames that mirror the structure of
the real Olist data so tests can run without the Kaggle CSVs.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def sample_products():
    return pd.DataFrame(
        {
            "product_id": ["p1", "p2", "p3"],
            "product_category_name": ["cat_a", "cat_b", "cat_a"],
            "product_photos_qty": [1, 2, 1],
            "product_weight_g": [200, 500, 300],
            "extra_col": [0, 0, 0],
        }
    )


@pytest.fixture()
def sample_translations():
    return pd.DataFrame(
        {
            "product_category_name": ["cat_a", "cat_b"],
            "product_category_name_english": ["electronics", "books"],
        }
    )


@pytest.fixture()
def sample_orders():
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "customer_id": ["c1", "c2", "c1"],
            "order_approved_at": [
                "2018-01-10",
                "2018-03-15",
                "2018-06-20",
            ],
            "order_status": ["delivered", "delivered", "delivered"],
        }
    )


@pytest.fixture()
def sample_payments():
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "payment_value": [100.0, 250.0, 150.0],
            "payment_installments": [1, 3, 2],
        }
    )


@pytest.fixture()
def sample_reviews():
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "review_id": ["r1", "r2", "r3"],
            "review_score": [5, 3, 4],
        }
    )


@pytest.fixture()
def sample_order_items():
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "order_item_id": [1, 1, 1],
            "product_id": ["p1", "p2", "p3"],
            "price": [90.0, 240.0, 140.0],
            "freight_value": [10.0, 15.0, 12.0],
        }
    )


@pytest.fixture()
def clustering_df():
    """Small numeric DataFrame ready for clustering."""
    rng = np.random.RandomState(42)
    n = 100
    return pd.DataFrame(
        {
            "avg_orders_price": rng.uniform(50, 500, n),
            "avg_review_score": rng.uniform(1, 5, n),
            "payment_installments": rng.uniform(1, 10, n),
            "cat_score": rng.uniform(0, 5000, n),
            "last_order": rng.uniform(0, 700, n),
        }
    )
