"""
Base-vs-fine-tuned comparison pipeline for Phase 3 clustering analysis.

Orchestrates clustering, visualization, and topic extraction tools into a
single callable analysis workflow. Each model (base and fine-tuned) is
evaluated independently at its own optimal K — they do NOT share a K value.

Provides:
  - build_comparison_table: side-by-side metrics DataFrame for both models
  - format_top_terms_table: readable string table of TF-IDF top terms
  - run_full_comparison: end-to-end analysis orchestration
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from tools.clustering import run_k_sweep, fit_and_save_kmeans, compute_cluster_metrics
from tools.topic_extraction import top_tfidf_terms_per_cluster, cluster_purity
from tools.visualization import compute_projections, plot_cluster_grid, plot_cluster_histogram


def build_comparison_table(
    ft_results: list[dict],
    base_results: list[dict],
) -> pd.DataFrame:
    """
    Build a side-by-side comparison DataFrame from K-sweep results.

    Each model's optimal K is selected independently by maximising ARI.
    This is intentional: fine-tuned and base embeddings may cluster best
    at different K values — forcing them to share K would invalidate the
    comparison (Research Pitfall 7).

    Args:
        ft_results:   K-sweep result list for fine-tuned embeddings.
                      Each dict has keys: k, silhouette, ari, nmi, inertia.
        base_results: K-sweep result list for base embeddings.
                      Same dict structure.

    Returns:
        DataFrame with columns: Model, Optimal K, Silhouette, ARI, NMI
        Two rows: "Fine-Tuned" and "Base"
    """
    ft_best = max(ft_results, key=lambda x: x["ari"])
    base_best = max(base_results, key=lambda x: x["ari"])

    rows = [
        {
            "Model": "Fine-Tuned",
            "Optimal K": ft_best["k"],
            "Silhouette": round(ft_best["silhouette"], 4),
            "ARI": round(ft_best["ari"], 4),
            "NMI": round(ft_best["nmi"], 4),
        },
        {
            "Model": "Base",
            "Optimal K": base_best["k"],
            "Silhouette": round(base_best["silhouette"], 4),
            "ARI": round(base_best["ari"], 4),
            "NMI": round(base_best["nmi"], 4),
        },
    ]
    return pd.DataFrame(rows, columns=["Model", "Optimal K", "Silhouette", "ARI", "NMI"])


def format_top_terms_table(top_terms: dict[int, list[str]]) -> str:
    """
    Format TF-IDF top-terms dict into a readable table string.

    Args:
        top_terms: Mapping from cluster_id (int) -> list of top term strings.
                   Produced by top_tfidf_terms_per_cluster.

    Returns:
        Multi-line string; each line has the format:
          "Cluster {id}: term1, term2, ..., termN"
        Clusters are sorted by ID ascending.
    """
    lines = []
    for cluster_id in sorted(top_terms.keys()):
        terms = ", ".join(top_terms[cluster_id])
        lines.append(f"Cluster {cluster_id}: {terms}")
    return "\n".join(lines)


def run_full_comparison(
    ft_embeddings: np.ndarray,
    base_embeddings: np.ndarray,
    true_labels: np.ndarray,
    raw_docs: list[str],
    artifacts_dir: str,
) -> dict:
    """
    Run the full Phase 3 analysis pipeline: independent K sweeps, comparison
    metrics table, artifact persistence, and all visualizations.

    Each model is evaluated at its own optimal K (selected by ARI).

    Steps:
        a) K sweep on fine-tuned embeddings
        b) K sweep on base embeddings
        c) Build comparison table -> saved as metrics_table.csv
        d) Fit + save final KMeans on fine-tuned at ft optimal K -> kmeans_model.pkl
        e) Save cluster labels -> cluster_labels.npy
        f) Compute UMAP + t-SNE projections for fine-tuned embeddings
        g) Plot cluster grid -> plots/cluster_visualization.png
        h) Extract TF-IDF top terms for fine-tuned clusters
        i) Compute purity + plot histogram -> plots/cluster_histogram.png
        j) Return summary dict

    Args:
        ft_embeddings:   Fine-tuned embedding array, shape (n_samples, embed_dim).
        base_embeddings: Base embedding array, shape (n_samples, embed_dim).
        true_labels:     Ground-truth integer category labels, shape (n_samples,).
        raw_docs:        Raw text strings (one per document) for TF-IDF.
        artifacts_dir:   Directory for all saved outputs.

    Returns:
        Dict with keys:
          - optimal_k (int): Fine-tuned model's best K
          - comparison_table (pd.DataFrame): metrics for both models
          - top_terms (dict[int, list[str]]): TF-IDF terms per cluster
          - per_cluster_purity (dict[int, float]): purity per cluster
          - overall_purity (float): weighted overall purity
          - paths (dict): artifact paths written to disk
    """
    artifacts_path = Path(artifacts_dir)
    plots_path = artifacts_path / "plots"
    artifacts_path.mkdir(parents=True, exist_ok=True)
    plots_path.mkdir(parents=True, exist_ok=True)

    # a) K sweep on fine-tuned embeddings
    ft_results = run_k_sweep(ft_embeddings, true_labels)

    # b) K sweep on base embeddings
    base_results = run_k_sweep(base_embeddings, true_labels)

    # c) Build comparison table
    comparison_table = build_comparison_table(ft_results, base_results)
    metrics_path = str(artifacts_path / "metrics_table.csv")
    comparison_table.to_csv(metrics_path, index=False)

    # Determine fine-tuned optimal K
    ft_best = max(ft_results, key=lambda x: x["ari"])
    optimal_k = ft_best["k"]

    # d) Fit + save final KMeans on fine-tuned embeddings
    kmeans_path = str(artifacts_path / "kmeans_model.pkl")
    km = fit_and_save_kmeans(ft_embeddings, optimal_k, kmeans_path)

    # e) Save cluster labels
    cluster_labels = km.labels_
    labels_path = str(artifacts_path / "cluster_labels.npy")
    np.save(labels_path, cluster_labels)

    # f) Compute UMAP + t-SNE projections for fine-tuned embeddings
    X_umap, X_tsne = compute_projections(ft_embeddings)

    # g) Plot cluster grid
    cluster_viz_path = str(plots_path / "cluster_visualization.png")
    plot_cluster_grid(X_umap, X_tsne, cluster_labels, true_labels, cluster_viz_path)

    # h) Extract TF-IDF top terms for fine-tuned clusters
    top_terms = top_tfidf_terms_per_cluster(raw_docs, cluster_labels)

    # i) Compute purity + plot histogram
    per_cluster_purity, overall_purity = cluster_purity(cluster_labels, true_labels)
    histogram_path = str(plots_path / "cluster_histogram.png")
    plot_cluster_histogram(cluster_labels, per_cluster_purity, histogram_path)

    paths = {
        "metrics_table": metrics_path,
        "kmeans_model": kmeans_path,
        "cluster_labels": labels_path,
        "cluster_visualization": cluster_viz_path,
        "cluster_histogram": histogram_path,
    }

    return {
        "optimal_k": optimal_k,
        "comparison_table": comparison_table,
        "top_terms": top_terms,
        "per_cluster_purity": per_cluster_purity,
        "overall_purity": overall_purity,
        "paths": paths,
    }
