"""Unit tests for tools/visualization.py — headless matplotlib via Agg backend."""

import os
import tempfile

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

from tools.visualization import (
    compute_projections,
    plot_cluster_grid,
    plot_loss_curve,
    plot_cluster_histogram,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(0)
N_SAMPLES = 50
N_DIMS = 20

EMBEDDINGS = RNG.standard_normal((N_SAMPLES, N_DIMS)).astype(np.float32)
# L2-normalise so they match the production use-case
norms = np.linalg.norm(EMBEDDINGS, axis=1, keepdims=True)
EMBEDDINGS = EMBEDDINGS / norms

CLUSTER_LABELS = (RNG.integers(0, 5, size=N_SAMPLES)).astype(int)
TRUE_LABELS = (RNG.integers(0, 5, size=N_SAMPLES)).astype(int)


# ---------------------------------------------------------------------------
# Task 1 tests
# ---------------------------------------------------------------------------

def test_compute_projections_shapes():
    """Both projections must return (n_samples, 2) arrays."""
    X_umap, X_tsne = compute_projections(EMBEDDINGS)
    assert X_umap.shape == (N_SAMPLES, 2), f"UMAP shape mismatch: {X_umap.shape}"
    assert X_tsne.shape == (N_SAMPLES, 2), f"t-SNE shape mismatch: {X_tsne.shape}"


def test_plot_cluster_grid_saves_file():
    """plot_cluster_grid must write a .png file at the requested path."""
    X_umap, X_tsne = compute_projections(EMBEDDINGS)
    with tempfile.TemporaryDirectory() as tmp:
        save_path = os.path.join(tmp, "cluster_grid.png")
        plot_cluster_grid(X_umap, X_tsne, CLUSTER_LABELS, TRUE_LABELS, save_path)
        assert os.path.isfile(save_path), "cluster_grid.png was not created"
        assert os.path.getsize(save_path) > 0, "cluster_grid.png is empty"


# ---------------------------------------------------------------------------
# Task 2 tests
# ---------------------------------------------------------------------------

def test_plot_loss_curve_saves():
    """plot_loss_curve must write a .png file."""
    loss_values = [1.0, 0.8, 0.6, 0.4]
    with tempfile.TemporaryDirectory() as tmp:
        save_path = os.path.join(tmp, "loss_curve.png")
        plot_loss_curve(loss_values, save_path)
        assert os.path.isfile(save_path), "loss_curve.png was not created"
        assert os.path.getsize(save_path) > 0, "loss_curve.png is empty"


def test_plot_cluster_histogram_saves():
    """plot_cluster_histogram must write a .png file."""
    labels = np.array([0, 0, 1, 1, 2, 2, 2, 3])
    purity = {0: 0.9, 1: 0.7, 2: 0.8, 3: 1.0}
    with tempfile.TemporaryDirectory() as tmp:
        save_path = os.path.join(tmp, "cluster_hist.png")
        plot_cluster_histogram(labels, purity, save_path)
        assert os.path.isfile(save_path), "cluster_hist.png was not created"
        assert os.path.getsize(save_path) > 0, "cluster_hist.png is empty"
