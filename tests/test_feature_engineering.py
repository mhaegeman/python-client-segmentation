"""Tests for the feature engineering module."""

import pandas as pd

from client_segmentation.data.feature_engineering import (
    compute_category_scores,
    assign_primary_category,
)


def test_compute_category_scores():
    products_orders = pd.DataFrame(
        {
            "product_category_name_english": ["electronics", "books", "electronics", "books", "electronics"],
            "price": [100, 50, 200, 30, 150],
        }
    )
    scores = compute_category_scores(products_orders)
    assert "cat_score" in scores.columns
    assert len(scores) == 2
    assert scores.iloc[0]["product_category_name_english"] == "electronics"


def test_assign_primary_category():
    df = pd.DataFrame(
        {
            "avg_orders_price": [100, 200],
            "_electronics": [3, 1],
            "_books": [1, 5],
        }
    )
    result = assign_primary_category(df)
    assert "product_category_name_english" in result.columns
    assert "_electronics" not in result.columns
    assert result.iloc[0]["product_category_name_english"] == "electronics"
    assert result.iloc[1]["product_category_name_english"] == "books"
