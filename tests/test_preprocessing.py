"""Tests for the preprocessing module."""

from client_segmentation.data.preprocessing import (
    merge_products,
    merge_orders,
    link_products_to_orders,
)


def test_merge_products(sample_products, sample_translations):
    result = merge_products(sample_products, sample_translations)
    assert "product_category_name_english" in result.columns
    assert len(result) == 3
    assert "extra_col" not in result.columns


def test_merge_orders(sample_orders, sample_payments, sample_reviews):
    result = merge_orders(sample_orders, sample_payments, sample_reviews)
    assert "payment_value" in result.columns
    assert "review_score" in result.columns
    assert len(result) == 3


def test_link_products_to_orders(
    sample_order_items, sample_products, sample_translations, sample_orders
):
    products = merge_products(sample_products, sample_translations)
    result = link_products_to_orders(sample_order_items, products, sample_orders)
    assert "customer_id" in result.columns
    assert "product_category_name_english" in result.columns
    assert len(result) == 3
