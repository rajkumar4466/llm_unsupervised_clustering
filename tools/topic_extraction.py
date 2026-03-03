"""
TF-IDF topic extraction and cluster purity utilities.

IMPORTANT: TF-IDF here operates on raw text strings, NOT on LLM embeddings.
Clustering is done in embedding space; TF-IDF is post-hoc interpretation only.

Provides:
  - top_tfidf_terms_per_cluster: extract top-N TF-IDF terms for each cluster
  - cluster_purity: per-cluster and overall purity against true labels
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def top_tfidf_terms_per_cluster(
    raw_docs: list[str],
    cluster_labels: np.ndarray,
    n_terms: int = 10,
) -> dict[int, list[str]]:
    """
    Extract the top TF-IDF terms for each cluster using raw text documents.

    Workflow:
      1. Fit a TfidfVectorizer on all raw_docs (once, globally).
      2. For each cluster, compute the mean TF-IDF score across its documents.
      3. Rank terms by mean score descending; return the top n_terms.

    NOTE: raw_docs are text strings. Never pass numpy embedding arrays here.
          This function is deliberately decoupled from the clustering step so
          that TF-IDF is purely a post-hoc label for discovered clusters.

    Args:
        raw_docs:       List of raw text strings (one per document).
        cluster_labels: Integer cluster assignments, shape (n_docs,).
        n_terms:        Number of top terms to return per cluster. Default 10.

    Returns:
        Dict mapping cluster_id (int) -> list of top term strings.
    """
    vectorizer = TfidfVectorizer(
        max_df=0.5,
        min_df=5,
        stop_words="english",
        max_features=10000,
    )
    X_tfidf = vectorizer.fit_transform(raw_docs)  # sparse (n_docs, vocab)
    # Use get_feature_names_out() — get_feature_names() removed in sklearn 1.2
    terms = vectorizer.get_feature_names_out()  # ndarray of str

    top: dict[int, list[str]] = {}
    for cluster_id in np.unique(cluster_labels):
        mask = cluster_labels == cluster_id
        cluster_tfidf = X_tfidf[mask]  # sparse sub-matrix for this cluster
        mean_tfidf = np.asarray(cluster_tfidf.mean(axis=0)).flatten()
        top_indices = mean_tfidf.argsort()[::-1][:n_terms]
        top[int(cluster_id)] = [terms[i] for i in top_indices]

    return top


def cluster_purity(
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
) -> tuple[dict[int, float], float]:
    """
    Compute per-cluster purity and overall (weighted) purity.

    Per-cluster purity is the fraction of documents in a cluster that belong to
    the most common true label in that cluster.

    Overall purity is a weighted average:
        overall = sum(cluster_size * per_cluster_purity[k]) / n_samples

    Empty clusters receive a purity of 0.0 and do not contribute to the weighted
    average.

    Args:
        cluster_labels: Predicted cluster assignments, shape (n_samples,).
        true_labels:    Ground-truth integer category labels, shape (n_samples,).

    Returns:
        (per_cluster_dict, overall_purity)
        per_cluster_dict: dict mapping cluster_id -> purity in [0, 1]
        overall_purity:   float in [0, 1]
    """
    # Ensure integer arrays for np.bincount
    cluster_labels = np.asarray(cluster_labels, dtype=int)
    true_labels = np.asarray(true_labels, dtype=int)

    n_samples = len(cluster_labels)
    per_cluster: dict[int, float] = {}

    for cluster_id in np.unique(cluster_labels):
        mask = cluster_labels == cluster_id
        cluster_size = int(mask.sum())

        if cluster_size == 0:
            per_cluster[int(cluster_id)] = 0.0
            continue

        cluster_true = true_labels[mask]
        # bincount requires non-negative labels — shift if needed
        shift = int(cluster_true.min())
        counts = np.bincount(cluster_true - shift)
        most_common_count = int(counts.max())
        per_cluster[int(cluster_id)] = most_common_count / cluster_size

    # Weighted average across clusters
    overall = sum(
        int((cluster_labels == k).sum()) * v
        for k, v in per_cluster.items()
    ) / n_samples

    return per_cluster, float(overall)
