"""Feature engineering for customer segmentation."""

import numpy as np
import pandas as pd


def compute_category_scores(products_orders: pd.DataFrame) -> pd.DataFrame:
    """Compute a revenue-based score for each product category.

    The score is derived from total revenue (sum of prices) per category,
    divided by 100 and rounded to an integer.

    Returns
    -------
    pd.DataFrame
        Columns: product_category_name_english, nb_products_sold, CA, cat_score
    """
    counts = (
        products_orders.groupby("product_category_name_english")
        .size()
        .reset_index(name="nb_products_sold")
    )
    revenue = (
        products_orders.groupby("product_category_name_english")["price"]
        .sum()
        .reset_index()
        .rename(columns={"price": "CA"})
    )
    scores = counts.merge(revenue, on="product_category_name_english", how="left")
    scores = scores.sort_values("CA", ascending=False).reset_index(drop=True)
    scores["cat_score"] = (scores["CA"] / 100).round(0)
    return scores


def assign_primary_category(df: pd.DataFrame) -> pd.DataFrame:
    """Identify each customer's primary product category from one-hot columns.

    Replaces the individual category columns with a single
    ``product_category_name_english`` column.
    """
    cat_cols = [c for c in df.columns if c.startswith("_")]
    if not cat_cols:
        return df

    df = df.copy()
    df["product_category_name_english"] = df[cat_cols].idxmax(axis=1)
    df["product_category_name_english"] = df["product_category_name_english"].str.lstrip("_")
    df = df.drop(columns=cat_cols)
    return df


def add_category_score(
    df: pd.DataFrame, category_scores: pd.DataFrame
) -> pd.DataFrame:
    """Merge the category score onto the customer DataFrame."""
    return df.merge(
        category_scores[["product_category_name_english", "cat_score"]],
        on="product_category_name_english",
        how="left",
    )


def compute_recency(
    df: pd.DataFrame, reference_offset_days: int = 1040
) -> pd.DataFrame:
    """Convert ``recency_order`` timestamps to days-since-last-order.

    Parameters
    ----------
    reference_offset_days : int
        Number of days subtracted from the raw recency value to simulate
        recent data.  The original analysis used 1040 to normalise dates
        relative to the analysis date.
    """
    df = df.copy()
    df["recency_order"] = pd.to_datetime(df["recency_order"]).dt.normalize()
    today = pd.Timestamp.today().normalize()
    df["last_order"] = (today - df["recency_order"]) / np.timedelta64(1, "D")
    df["last_order"] = df["last_order"] - reference_offset_days
    df = df.drop(columns=["recency_order"])
    return df


def drop_low_variance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Remove nb_orders and nb_reviews (most customers have exactly 1)."""
    return df.drop(columns=["nb_orders", "nb_reviews"], errors="ignore")


def prepare_clustering_dataset(
    df: pd.DataFrame,
    products_orders: pd.DataFrame,
    reference_offset_days: int = 1040,
) -> pd.DataFrame:
    """Full feature-engineering pipeline from aggregated customer data to
    clustering-ready DataFrame.

    Steps:
    1. Drop low-variance features (nb_orders, nb_reviews)
    2. Assign primary product category
    3. Compute and merge category scores
    4. Compute recency in days
    5. Drop intermediate columns

    Returns a DataFrame indexed by ``customer_unique_id`` with numeric
    features ready for scaling and clustering.
    """
    cat_scores = compute_category_scores(products_orders)

    df = drop_low_variance_features(df)
    df = assign_primary_category(df)
    df = add_category_score(df, cat_scores)
    df = compute_recency(df, reference_offset_days=reference_offset_days)
    df = df.drop(columns=["product_category_name_english"], errors="ignore")
    return df
