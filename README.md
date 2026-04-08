# Customer Segmentation for E-Commerce

[![CI](https://github.com/mhaegeman/python-client-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/mhaegeman/python-client-segmentation/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)

An unsupervised machine learning pipeline that segments e-commerce customers into
actionable groups based on purchasing behavior, using **KMeans clustering** on the
[Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

---

## What Does This Project Do?

Online retailers serve thousands of customers with very different buying habits.
This pipeline answers one core question:

> **Which distinct customer segments exist, and how should we treat each one differently?**

It ingests 9 raw CSV files from the Olist public dataset, engineers meaningful
features at the customer level, and clusters them into **5 segments** with
interpretable profiles:

| Segment | Profile | Key Characteristics |
|---|---|---|
| **Cluster 0** | The Budget Shopper | Low order value, high satisfaction, few installments |
| **Cluster 1** | The One-Timer | Single recent purchase, average spend |
| **Cluster 2** | The Premium Buyer | High order value, many installments, premium categories |
| **Cluster 3** | The Satisfied Regular | Moderate spend, highest review scores |
| **Cluster 4** | The Lapsed Customer | High recency (days since last order), varied spend |

These segments can directly inform **targeted marketing campaigns**, **retention
strategies**, and **personalized recommendations**.

---

## Pipeline Architecture

```
                    ┌──────────────────────────────────────────┐
                    │            Raw Data (9 CSVs)             │
                    │  customers, orders, payments, reviews,   │
                    │  products, sellers, geolocation, items,  │
                    │  category translations                   │
                    └──────────────┬───────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────┐
                    │        1. Data Loading & Merging         │
                    │  loader.py  →  preprocessing.py          │
                    │  Merge 9 tables into customer-centric    │
                    │  DataFrame (1 row = 1 unique customer)   │
                    └──────────────┬───────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────┐
                    │       2. Feature Engineering              │
                    │  feature_engineering.py                   │
                    │  • Average order price                    │
                    │  • Review score                           │
                    │  • Payment installments                   │
                    │  • Product category score (revenue-based) │
                    │  • Recency (days since last order)        │
                    └──────────────┬───────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────┐
                    │         3. Clustering (KMeans)            │
                    │  clustering.py                            │
                    │  StandardScaler → KMeans (k=5)            │
                    │  Validated via elbow curve + silhouette   │
                    └──────────────┬───────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────┐
                    │      4. Evaluation & Profiling            │
                    │  evaluation.py  →  plots.py               │
                    │  • Cluster profiles (mean features)       │
                    │  • Silhouette score                       │
                    │  • Temporal stability (ARI / AMI)         │
                    │  • t-SNE visualization                    │
                    └──────────────────────────────────────────┘
```

---

## Project Structure

```
.
├── config/
│   └── config.yaml                 # Pipeline parameters (n_clusters, etc.)
├── notebooks/
│   ├── 1_Exploration.ipynb         # Original EDA notebook (reference)
│   └── 2_Segmentation.ipynb        # Original clustering notebook (reference)
├── scripts/
│   └── run_pipeline.py             # CLI entry point for the full pipeline
├── src/client_segmentation/
│   ├── data/
│   │   ├── loader.py               # Load raw CSVs into DataFrames
│   │   ├── preprocessing.py        # Merge, aggregate, clean
│   │   └── feature_engineering.py  # Category scores, recency, etc.
│   ├── models/
│   │   ├── clustering.py           # KMeans & DBSCAN implementations
│   │   └── evaluation.py           # Silhouette, profiles, stability
│   └── visualization/
│       └── plots.py                # Distributions, t-SNE, profiles
├── tests/
│   ├── conftest.py                 # Shared synthetic data fixtures
│   ├── test_loader.py
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_clustering.py
│   └── test_evaluation.py
├── .github/workflows/ci.yml       # Lint + test on Python 3.10/3.11/3.12
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/mhaegeman/python-client-segmentation.git
cd python-client-segmentation
pip install -e ".[dev]"
```

### 2. Get the data

Download the [Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
from Kaggle and place the CSV files in `data/raw/`:

```bash
mkdir -p data/raw
# Move your downloaded CSVs into data/raw/
```

### 3. Run the pipeline

```bash
python scripts/run_pipeline.py --data-dir data/raw --output-dir output
```

This produces three files in `output/`:
- `customers_clustering.csv` -- Feature-engineered customer dataset
- `cluster_profiles.csv` -- Average metrics per cluster
- `stability_report.csv` -- Temporal stability scores (ARI & AMI)

### 4. Run tests

```bash
pytest --cov=client_segmentation
```

Tests use synthetic data and do not require the Kaggle CSVs.

---

## Configuration

All pipeline parameters live in [`config/config.yaml`](config/config.yaml):

```yaml
clustering:
  n_clusters: 5
  random_state: 42

features:
  recency_offset_days: 1040
```

---

## Key Technical Decisions

| Decision | Rationale |
|---|---|
| **KMeans over DBSCAN** | DBSCAN could not separate clusters in this high-density dataset; KMeans with k=5 validated via elbow + silhouette |
| **Category score feature** | Revenue-weighted product category collapses 72 one-hot columns into a single meaningful feature |
| **Recency normalization** | Days-since-last-order offset to simulate current data from a static dataset |
| **Model refresh: every 9 months** | Temporal stability analysis (ARI > 0.8) shows segments hold for ~15 months of data, suggesting a 9-month retraining cadence |

---

## Dataset

**Source**: [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle)

- ~100K orders from 2016-2018
- 9 relational CSV files
- Covers: orders, payments, reviews, products, sellers, customers, geolocation

---

## Tech Stack

- **Python 3.10+**
- **pandas** -- Data manipulation and feature engineering
- **scikit-learn** -- StandardScaler, KMeans, DBSCAN, silhouette, t-SNE
- **matplotlib / seaborn** -- Visualization
- **pytest** -- Testing with synthetic fixtures
- **GitHub Actions** -- CI (lint + test across Python 3.10-3.12)

---

## License

MIT
