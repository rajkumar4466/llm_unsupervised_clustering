"""
Visualization toolkit for Phase 3 clustering analysis.

Pure Python functions that generate all Phase 3 visualizations.
Runs on CPU, takes numpy arrays as input, saves matplotlib figures to disk.
Independent of agent framework.
"""

from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def compute_projections(
    embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute UMAP and t-SNE 2D projections of embeddings.

    UMAP uses cosine metric (appropriate for L2-normalized embeddings).
    t-SNE uses PCA pre-reduction to 50 dims before fitting.

    Parameters
    ----------
    embeddings:
        Array of shape (n_samples, n_dims) — L2-normalized sentence embeddings.

    Returns
    -------
    X_umap:
        UMAP projection of shape (n_samples, 2).
    X_tsne:
        t-SNE projection of shape (n_samples, 2).
    """
    # UMAP — cosine metric for L2-normalized embeddings
    reducer = umap.UMAP(
        n_components=2,
        metric="cosine",
        n_neighbors=15,
        min_dist=0.1,
        random_state=42,
    )
    X_umap = reducer.fit_transform(embeddings)

    # PCA pre-reduction before t-SNE (speeds up + improves quality)
    n_pca_components = min(50, embeddings.shape[1])
    pca = PCA(n_components=n_pca_components, random_state=42)
    embeddings_pca = pca.fit_transform(embeddings)

    # t-SNE — max_iter (not n_iter, removed in sklearn 1.8)
    tsne = TSNE(
        n_components=2,
        perplexity=40,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
        method="barnes_hut",
        random_state=42,
        n_jobs=-1,
    )
    X_tsne = tsne.fit_transform(embeddings_pca)

    return X_umap, X_tsne


# ---------------------------------------------------------------------------
# Cluster grid plot
# ---------------------------------------------------------------------------

def plot_cluster_grid(
    X_umap: np.ndarray,
    X_tsne: np.ndarray,
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
    save_path: str,
) -> None:
    """Plot 2x2 grid comparing discovered clusters vs true labels for UMAP and t-SNE.

    Parameters
    ----------
    X_umap:
        UMAP projection, shape (n_samples, 2).
    X_tsne:
        t-SNE projection, shape (n_samples, 2).
    cluster_labels:
        Integer cluster IDs from K-Means, shape (n_samples,).
    true_labels:
        Ground-truth integer labels, shape (n_samples,).
    save_path:
        File path to save the PNG figure.
    """
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))

    cmap = "tab20"
    scatter_kwargs = dict(s=1, alpha=0.6, cmap=cmap)

    # Row 0: UMAP
    axs[0, 0].scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels, **scatter_kwargs)
    axs[0, 0].set_title("UMAP — Discovered Clusters")
    axs[0, 0].set_xlabel("UMAP-1")
    axs[0, 0].set_ylabel("UMAP-2")

    axs[0, 1].scatter(X_umap[:, 0], X_umap[:, 1], c=true_labels, **scatter_kwargs)
    axs[0, 1].set_title("UMAP — True Labels")
    axs[0, 1].set_xlabel("UMAP-1")
    axs[0, 1].set_ylabel("UMAP-2")

    # Row 1: t-SNE
    axs[1, 0].scatter(X_tsne[:, 0], X_tsne[:, 1], c=cluster_labels, **scatter_kwargs)
    axs[1, 0].set_title("t-SNE — Discovered Clusters")
    axs[1, 0].set_xlabel("t-SNE-1")
    axs[1, 0].set_ylabel("t-SNE-2")

    axs[1, 1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=true_labels, **scatter_kwargs)
    axs[1, 1].set_title("t-SNE — True Labels")
    axs[1, 1].set_xlabel("t-SNE-1")
    axs[1, 1].set_ylabel("t-SNE-2")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Loss curve plot
# ---------------------------------------------------------------------------

def plot_loss_curve(
    loss_values: list[float],
    save_path: str,
    title: str = "Training Loss Curve",
) -> None:
    """Plot training loss over steps and save to disk.

    Parameters
    ----------
    loss_values:
        Sequence of loss values recorded during training (one per step/epoch).
    save_path:
        File path to save the PNG figure.
    title:
        Plot title.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(loss_values)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Cluster histogram
# ---------------------------------------------------------------------------

def plot_cluster_histogram(
    cluster_labels: np.ndarray,
    per_cluster_purity: dict[int, float],
    save_path: str,
) -> None:
    """Plot document count per cluster and purity bar chart side by side.

    Parameters
    ----------
    cluster_labels:
        Integer cluster IDs, shape (n_samples,).
    per_cluster_purity:
        Mapping from cluster ID to purity score in [0, 1].
    save_path:
        File path to save the PNG figure.
    """
    cluster_ids, counts = np.unique(cluster_labels, return_counts=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: document count per cluster
    ax1.bar(cluster_ids, counts)
    ax1.set_xlabel("Cluster ID")
    ax1.set_ylabel("Document Count")
    ax1.set_title("Documents per Cluster")

    # Right: purity per cluster
    purity_ids = sorted(per_cluster_purity.keys())
    purity_vals = [per_cluster_purity[k] for k in purity_ids]
    ax2.bar(purity_ids, purity_vals)
    ax2.set_xlabel("Cluster ID")
    ax2.set_ylabel("Purity")
    ax2.set_title("Per-Cluster Purity")
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
