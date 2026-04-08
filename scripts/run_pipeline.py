#!/usr/bin/env python3
"""End-to-end customer segmentation pipeline.

Usage
-----
    python scripts/run_pipeline.py --data-dir data/raw --output-dir output

The pipeline runs through four stages:
    1. Load & merge raw Olist CSV datasets
    2. Engineer customer-level features
    3. Cluster customers using KMeans
    4. Evaluate and profile the resulting segments
"""

import argparse
import logging
from pathlib import Path

import yaml

from client_segmentation.data.loader import load_datasets
from client_segmentation.data.preprocessing import (
    add_category_dummies,
    aggregate_customer_features,
    group_by_unique_customer,
    link_products_to_orders,
    merge_orders,
    merge_products,
)
from client_segmentation.data.feature_engineering import prepare_clustering_dataset
from client_segmentation.models.clustering import segment_customers
from client_segmentation.models.evaluation import (
    build_cluster_profiles,
    compute_silhouette,
    evaluate_temporal_stability,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f)
    return {}


def main(data_dir: str, output_dir: str, config_path: str = "config/config.yaml") -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    cfg = load_config(config_path)
    n_clusters = cfg.get("clustering", {}).get("n_clusters", 5)
    random_state = cfg.get("clustering", {}).get("random_state", 42)
    recency_offset = cfg.get("features", {}).get("recency_offset_days", 1040)

    # ------------------------------------------------------------------
    # Stage 1: Load and merge
    # ------------------------------------------------------------------
    log.info("Loading datasets from %s", data_dir)
    datasets = load_datasets(data_dir)

    products = merge_products(
        datasets["products"], datasets["product_category_translation"]
    )
    orders_enriched = merge_orders(
        datasets["orders"], datasets["order_payments"], datasets["order_reviews"]
    )
    products_orders = link_products_to_orders(
        datasets["order_items"], products, datasets["orders"]
    )

    # ------------------------------------------------------------------
    # Stage 2: Feature engineering
    # ------------------------------------------------------------------
    log.info("Aggregating customer features")
    customers_agg = aggregate_customer_features(
        datasets["customers"], orders_enriched, products_orders
    )
    customers_with_cats = add_category_dummies(customers_agg, products_orders)
    customers_grouped = group_by_unique_customer(customers_with_cats)

    log.info("Engineering features")
    clustering_df = prepare_clustering_dataset(
        customers_grouped, products_orders, reference_offset_days=recency_offset
    )
    clustering_df.to_csv(output / "customers_clustering.csv")
    log.info("Saved clustering dataset → %s", output / "customers_clustering.csv")

    # ------------------------------------------------------------------
    # Stage 3: Clustering
    # ------------------------------------------------------------------
    log.info("Running KMeans clustering (k=%d)", n_clusters)
    result = segment_customers(
        clustering_df, n_clusters=n_clusters, random_state=random_state
    )
    sil = compute_silhouette(result.scaled_data, result.labels)
    log.info("Silhouette score: %.4f", sil)

    # ------------------------------------------------------------------
    # Stage 4: Evaluation
    # ------------------------------------------------------------------
    log.info("Building cluster profiles")
    clean_df = clustering_df.dropna().copy()
    clean_df["cluster"] = result.labels
    profiles = build_cluster_profiles(clustering_df, result.labels)
    profiles.to_csv(output / "cluster_profiles.csv", index=False)
    log.info("Saved cluster profiles → %s", output / "cluster_profiles.csv")

    feature_cols = [c for c in clean_df.columns if c != "cluster"]
    stability = evaluate_temporal_stability(
        clean_df, result.model, result.scaler, feature_cols=feature_cols
    )
    stability.to_csv(output / "stability_report.csv", index=False)
    log.info("Saved stability report → %s", output / "stability_report.csv")

    log.info("Pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Segmentation Pipeline")
    parser.add_argument(
        "--data-dir",
        default="data/raw",
        help="Path to directory containing raw CSV files (default: data/raw)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Path to write results (default: output)",
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML config file (default: config/config.yaml)",
    )
    args = parser.parse_args()
    main(args.data_dir, args.output_dir, config_path=args.config)
