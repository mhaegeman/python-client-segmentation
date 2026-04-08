"""Plotting utilities for exploration and cluster analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.manifold import TSNE


def plot_distribution(
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str = "Number of clients",
    bins: int = 100,
    xlim: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a histogram for a single feature."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    series.hist(bins=bins, ax=ax)
    if xlim:
        ax.set_xlim(*xlim)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_elbow_curve(
    inertias: list[float],
    k_range: range,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot the elbow / inertia curve for KMeans cluster selection."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_title("Elbow Curve (KMeans)")
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Inertia")
    ax.plot(list(k_range), inertias, marker="o")
    ax.set_xticks(list(k_range))
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_silhouette_curve(
    scores: list[float],
    k_range: range,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot silhouette scores for varying k."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_title("Silhouette Score vs. Number of Clusters")
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Silhouette score")
    ax.plot(list(k_range), scores, marker="o", color="tab:orange")
    ax.set_xticks(list(k_range))
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_tsne(
    data: np.ndarray,
    labels: np.ndarray | None = None,
    perplexity: int = 50,
    title: str = "t-SNE Projection",
    save_path: str | Path | None = None,
    random_state: int = 42,
) -> plt.Figure:
    """Compute t-SNE and scatter-plot the 2D projection."""
    embedding = TSNE(
        n_components=2, perplexity=perplexity, random_state=random_state
    ).fit_transform(data)

    colors = ["#e63946", "#2a9d8f", "#457b9d", "#e9c46a", "#f4a261"]
    fig, ax = plt.subplots(figsize=(8, 8))
    if labels is not None:
        for k in np.unique(labels):
            mask = labels == k
            ax.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                s=5,
                label=f"Cluster {k}",
                color=colors[k % len(colors)],
            )
        ax.legend(markerscale=4)
    else:
        ax.scatter(embedding[:, 0], embedding[:, 1], s=5, alpha=0.6)

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_cluster_profiles(
    profiles: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Bar charts comparing clusters across key metrics."""
    metric_cols = [c for c in profiles.columns if c not in ("cluster", "effectif_pct")]
    n_metrics = len(metric_cols)

    fig, axes = plt.subplots(n_metrics, 1, figsize=(12, 3 * n_metrics), sharex=True)
    if n_metrics == 1:
        axes = [axes]

    palette = "rocket"
    for ax, col in zip(axes, metric_cols):
        sns.barplot(x="cluster", y=col, data=profiles, palette=palette, ax=ax)
        ax.axhline(0, color="k", clip_on=False)
        ax.set_ylabel(col.replace("_", " ").title())
        for _, row in profiles.iterrows():
            ax.text(
                row["cluster"],
                row[col],
                f"{row[col]:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    axes[-1].set_xlabel("Cluster")
    fig.suptitle("Customer Segment Profiles", fontsize=14, y=1.01)
    sns.despine(bottom=True)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_stability(
    stability_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Line chart of ARI and AMI across time windows."""
    fig, ax = plt.subplots(figsize=(10, 6))
    window_cols = [c for c in stability_df.columns if c != "metric"]
    for _, row in stability_df.iterrows():
        ax.plot(window_cols, row[window_cols].values, marker="o", label=row["metric"])
    ax.set_title("Clustering Stability Over Time Windows")
    ax.set_xlabel("Historical window")
    ax.set_ylabel("Score")
    ax.legend()
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
