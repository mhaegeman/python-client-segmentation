"""Load raw Olist e-commerce CSV datasets."""

from pathlib import Path

import pandas as pd


DATASET_FILES = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]


def load_datasets(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load all raw CSV files from *data_dir* and return them keyed by a
    short descriptive name.

    Parameters
    ----------
    data_dir : str | Path
        Directory containing the Olist CSV files.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of dataset name to DataFrame.

    Raises
    ------
    FileNotFoundError
        If any expected CSV file is missing from *data_dir*.
    """
    data_dir = Path(data_dir)
    missing = [f for f in DATASET_FILES if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing dataset files in {data_dir}: {missing}"
        )

    return {
        "customers": pd.read_csv(data_dir / "olist_customers_dataset.csv"),
        "geolocation": pd.read_csv(data_dir / "olist_geolocation_dataset.csv"),
        "order_items": pd.read_csv(data_dir / "olist_order_items_dataset.csv"),
        "order_payments": pd.read_csv(data_dir / "olist_order_payments_dataset.csv"),
        "order_reviews": pd.read_csv(data_dir / "olist_order_reviews_dataset.csv"),
        "orders": pd.read_csv(data_dir / "olist_orders_dataset.csv"),
        "products": pd.read_csv(data_dir / "olist_products_dataset.csv"),
        "sellers": pd.read_csv(data_dir / "olist_sellers_dataset.csv"),
        "product_category_translation": pd.read_csv(
            data_dir / "product_category_name_translation.csv"
        ),
    }
