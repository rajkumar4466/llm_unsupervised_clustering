"""
Clustering toolkit for unsupervised text clustering pipeline.

Provides:
  - run_k_sweep: sweep K=5..30 with multi-metric evaluation
  - fit_and_save_kmeans: fit and persist KMeans model
  - compute_cluster_metrics: compute silhouette/ARI/NMI for a single label set
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def run_k_sweep(
    embeddings: np.ndarray,
    true_labels: np.ndarray,
    k_range: range = range(5, 31),
) -> list[dict]:
    """
    Sweep K-Means over a range of K values and evaluate with multiple metrics.

    For each K in k_range, fits KMeans(init='k-means++', n_init='auto', random_state=42)
    and computes:
      - silhouette score (internal metric, sampled for speed)
      - ARI against true_labels (external metric — most reliable for K selection)
      - NMI against true_labels (external metric)
      - inertia (within-cluster sum of squared distances)

    Optimal K should be selected by maximising ARI, NOT silhouette alone.
    Silhouette is biased toward K=5-8 on 20 Newsgroups; ARI aligns with ground truth.

    Args:
        embeddings:  L2-normalised embedding array, shape (n_samples, embed_dim)
        true_labels: Integer ground-truth category labels, shape (n_samples,)
        k_range:     Range of K values to evaluate. Default range(5, 31).

    Returns:
        List of dicts, one per K, with keys: k, silhouette, ari, nmi, inertia
    """
    results: list[dict] = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init="auto", random_state=42)
        pred = km.fit_predict(embeddings)
        sil = silhouette_score(
            embeddings, pred, sample_size=min(2000, len(pred)), random_state=42
        )
        results.append(
            {
                "k": k,
                "silhouette": float(sil),
                "ari": float(adjusted_rand_score(true_labels, pred)),
                "nmi": float(normalized_mutual_info_score(true_labels, pred)),
                "inertia": float(km.inertia_),
            }
        )
    return results


def fit_and_save_kmeans(
    embeddings: np.ndarray,
    optimal_k: int,
    save_path: str,
) -> KMeans:
    """
    Fit a final KMeans model at optimal_k and persist it to disk.

    Saves:
      - save_path: joblib-serialised KMeans object (.pkl)
      - <save_path_stem>_labels.npy: cluster label array (np.ndarray of int)

    The saved model preserves cluster_centers_, labels_, and inertia_ and can be
    reloaded with joblib.load(save_path) for inference in Phase 4.

    Args:
        embeddings: L2-normalised embedding array, shape (n_samples, embed_dim)
        optimal_k:  Number of clusters determined by run_k_sweep (select by ARI)
        save_path:  File path for the .pkl model output (parent dir must exist)

    Returns:
        The fitted KMeans object.
    """
    save_path_obj = Path(save_path)
    save_path_obj.parent.mkdir(parents=True, exist_ok=True)

    km = KMeans(n_clusters=optimal_k, init="k-means++", n_init="auto", random_state=42)
    km.fit(embeddings)

    # Persist model
    joblib.dump(km, save_path)

    # Persist cluster labels alongside the model
    labels_path = save_path_obj.parent / f"{save_path_obj.stem}_labels.npy"
    np.save(str(labels_path), km.labels_)

    return km


def compute_cluster_metrics(
    embeddings: np.ndarray,
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
) -> dict:
    """
    Compute clustering quality metrics for a single set of cluster assignments.

    Used to build the base-vs-fine-tuned comparison table — each model's embeddings
    are clustered at their own optimal K and evaluated here.

    Args:
        embeddings:     L2-normalised embedding array, shape (n_samples, embed_dim)
        cluster_labels: Predicted cluster assignments, shape (n_samples,)
        true_labels:    Ground-truth category labels, shape (n_samples,)

    Returns:
        Dict with keys: silhouette (float), ari (float), nmi (float)
    """
    sil = silhouette_score(
        embeddings,
        cluster_labels,
        sample_size=min(2000, len(cluster_labels)),
        random_state=42,
    )
    return {
        "silhouette": float(sil),
        "ari": float(adjusted_rand_score(true_labels, cluster_labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, cluster_labels)),
    }
