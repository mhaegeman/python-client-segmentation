"""Merge and aggregate raw datasets into a single customer-centric DataFrame."""

import pandas as pd


def merge_products(
    products: pd.DataFrame, translations: pd.DataFrame
) -> pd.DataFrame:
    """Join product info with English category translations."""
    merged = products.merge(translations, on="product_category_name", how="left")
    return merged[
        ["product_id", "product_category_name_english", "product_photos_qty", "product_weight_g"]
    ]


def merge_orders(
    orders: pd.DataFrame,
    payments: pd.DataFrame,
    reviews: pd.DataFrame,
) -> pd.DataFrame:
    """Combine orders with payment and review information."""
    result = orders.merge(payments, on="order_id", how="left")
    result = result.merge(reviews, on="order_id", how="left")
    return result


def link_products_to_orders(
    order_items: pd.DataFrame,
    products: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """Attach product details and customer ID to each order item."""
    result = order_items.merge(products, on="product_id", how="left")
    result = result.merge(
        orders[["order_id", "customer_id"]], on="order_id", how="left"
    )
    return result


def aggregate_customer_features(
    customers: pd.DataFrame,
    orders_enriched: pd.DataFrame,
    products_orders: pd.DataFrame,
) -> pd.DataFrame:
    """Build a customer-level DataFrame with aggregated order and product features.

    Aggregations include number of orders, recency, average order price,
    average review score, payment installments, and product-level metrics.
    """
    customers = customers.sort_values("customer_id").copy()

    # Order-level aggregations
    nb_orders = (
        orders_enriched[["order_id", "customer_id"]]
        .groupby("customer_id")
        .count()
        .values
    )
    nb_reviews = (
        orders_enriched[["review_id", "customer_id"]]
        .groupby("customer_id")
        .count()
        .values
    )
    recency_order = (
        orders_enriched[["order_approved_at", "customer_id"]]
        .groupby("customer_id")
        .max()
        .values
    )
    avg_metrics = (
        orders_enriched[
            ["payment_value", "review_score", "payment_installments", "customer_id"]
        ]
        .groupby("customer_id")
        .mean()
        .values
    )

    customers["nb_orders"] = nb_orders
    customers["nb_reviews"] = nb_reviews
    customers["recency_order"] = recency_order
    customers["avg_orders_price"] = avg_metrics[:, 0]
    customers["avg_review_score"] = avg_metrics[:, 1]
    customers["payment_installments"] = avg_metrics[:, 2]

    # Product-level aggregations
    nb_products = (
        products_orders[["customer_id", "order_item_id"]]
        .groupby("customer_id")
        .sum()
    )
    avg_products = (
        products_orders[
            ["customer_id", "price", "freight_value", "product_photos_qty", "product_weight_g"]
        ]
        .groupby("customer_id")
        .mean()
    )

    result = customers.merge(nb_products, on="customer_id", how="left").merge(
        avg_products, on="customer_id", how="left"
    )
    result = result.rename(
        columns={"price": "avg_product_price", "freight_value": "avg_freight_value"}
    )
    return result


def add_category_dummies(
    customers: pd.DataFrame,
    products_orders: pd.DataFrame,
) -> pd.DataFrame:
    """One-hot encode product categories and aggregate per customer."""
    cat_dummies = pd.get_dummies(
        products_orders[["product_category_name_english"]], prefix=""
    )
    cat_with_customer = pd.concat(
        [products_orders[["customer_id"]], cat_dummies], axis=1
    )
    cat_cols = [c for c in cat_with_customer.columns if c.startswith("_")]
    cat_agg = cat_with_customer.groupby("customer_id")[cat_cols].sum()
    return customers.merge(cat_agg, on="customer_id", how="left")


def group_by_unique_customer(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse rows from customer_id to customer_unique_id level."""
    df = df.drop(
        ["customer_id", "customer_zip_code_prefix", "customer_city", "customer_state", "order_item_id"],
        axis=1,
        errors="ignore",
    )

    mean_cols = ["avg_orders_price", "avg_review_score", "payment_installments"]
    max_cols = ["recency_order"]
    sum_cols = [
        c for c in df.columns
        if c not in mean_cols + max_cols + [
            "customer_unique_id", "avg_product_price", "avg_freight_value",
            "product_photos_qty", "product_weight_g",
        ]
    ]

    grouped_mean = df[["customer_unique_id"] + mean_cols].groupby("customer_unique_id").mean()
    grouped_max = df[["customer_unique_id"] + max_cols].groupby("customer_unique_id").max()
    grouped_sum = df[["customer_unique_id"] + sum_cols].groupby("customer_unique_id").sum()

    result = grouped_mean.merge(grouped_max, on="customer_unique_id", how="left")
    result = result.merge(grouped_sum, on="customer_unique_id", how="left")
    return result
