"""
Tests for tools/comparison.py.

Tests:
  - test_build_comparison_table_structure: DataFrame shape/columns/independent K
  - test_format_top_terms: output string contains expected cluster headers
  - test_run_full_comparison_integration: end-to-end with synthetic make_blobs data
"""
from __future__ import annotations

import os
import tempfile

import matplotlib
matplotlib.use("Agg")  # headless rendering for pytest

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.preprocessing import normalize

from tools.comparison import (
    build_comparison_table,
    format_top_terms_table,
    run_full_comparison,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_results(best_k: int, n_extra: int = 2) -> list[dict]:
    """Create a minimal K-sweep result list with one clearly-best entry."""
    results = []
    for i, k in enumerate(range(5, 5 + n_extra + 1)):
        ari = 0.9 if k == best_k else 0.1 * i
        results.append(
            {
                "k": k,
                "silhouette": 0.4 + 0.01 * i,
                "ari": ari,
                "nmi": 0.3 + 0.01 * i,
                "inertia": 1000.0 - i * 10,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Test: build_comparison_table
# ---------------------------------------------------------------------------

def test_build_comparison_table_structure():
    """Comparison table has correct shape, columns, and independent optimal K."""
    # Fine-tuned best at K=8, base best at K=6
    ft_results = _make_synthetic_results(best_k=8)
    base_results = _make_synthetic_results(best_k=6)
    # Override the K values so they differ
    ft_results[0]["k"] = 8
    ft_results[0]["ari"] = 0.9
    base_results[0]["k"] = 6
    base_results[0]["ari"] = 0.95

    df = build_comparison_table(ft_results, base_results)

    # Shape
    assert df.shape == (2, 5), f"Expected (2, 5) rows x cols, got {df.shape}"

    # Columns
    expected_cols = ["Model", "Optimal K", "Silhouette", "ARI", "NMI"]
    assert list(df.columns) == expected_cols, f"Unexpected columns: {df.columns.tolist()}"

    # Model names
    assert set(df["Model"].tolist()) == {"Fine-Tuned", "Base"}

    # Independent optimal K: each row picks its own best
    ft_row = df[df["Model"] == "Fine-Tuned"].iloc[0]
    base_row = df[df["Model"] == "Base"].iloc[0]
    # ft best is the row with ari=0.9 (k=8) and base best is ari=0.95 (k=6)
    assert ft_row["Optimal K"] == 8, f"Expected ft Optimal K=8, got {ft_row['Optimal K']}"
    assert base_row["Optimal K"] == 6, f"Expected base Optimal K=6, got {base_row['Optimal K']}"


# ---------------------------------------------------------------------------
# Test: format_top_terms_table
# ---------------------------------------------------------------------------

def test_format_top_terms():
    """Output string contains expected cluster headers for all cluster IDs."""
    top_terms = {
        0: ["cat", "dog", "pet"],
        1: ["python", "java", "code"],
        2: ["finance", "stock", "market"],
    }
    result = format_top_terms_table(top_terms)

    assert "Cluster 0:" in result
    assert "Cluster 1:" in result
    assert "Cluster 2:" in result

    # Check terms appear in output
    assert "cat" in result
    assert "python" in result
    assert "finance" in result

    # Three lines, one per cluster
    lines = [l for l in result.strip().split("\n") if l]
    assert len(lines) == 3, f"Expected 3 lines, got {len(lines)}: {result}"


# ---------------------------------------------------------------------------
# Test: run_full_comparison integration
# ---------------------------------------------------------------------------

def test_run_full_comparison_integration():
    """
    End-to-end integration test using make_blobs synthetic data.

    Verifies:
      - All artifact files are created in the temp directory
      - Returned dict has all expected keys with correct types
    """
    rng = np.random.RandomState(42)

    # Generate synthetic embeddings (100 samples, 3 true clusters, 10 dims)
    # Use make_blobs then L2-normalize to mimic real embedding arrays
    X, true_labels = make_blobs(
        n_samples=100, n_features=10, centers=3, random_state=42
    )
    ft_embeddings = normalize(X, norm="l2").astype(np.float32)

    # Base embeddings: slightly noisier version of the same data
    noise = rng.randn(*X.shape) * 0.5
    base_embeddings = normalize(X + noise, norm="l2").astype(np.float32)

    # Raw docs with enough vocabulary diversity for TF-IDF (min_df=5 in vectorizer)
    # Each cluster gets distinct repeated terms so TF-IDF has signal to work with
    cluster_vocab = {
        0: ["science", "physics", "chemistry", "biology", "research", "laboratory",
            "experiment", "hypothesis", "molecule", "quantum"],
        1: ["python", "java", "software", "algorithm", "database", "network",
            "programming", "function", "object", "variable"],
        2: ["finance", "stock", "market", "investment", "portfolio", "dividend",
            "equity", "capital", "revenue", "profit"],
    }
    rng2 = np.random.RandomState(7)
    raw_docs = []
    for i in range(100):
        label = int(true_labels[i])
        vocab = cluster_vocab[label]
        # Pick 8 terms with replacement to form a realistic document
        chosen = rng2.choice(vocab, size=8, replace=True)
        raw_docs.append(" ".join(chosen))

    with tempfile.TemporaryDirectory() as tmp_dir:
        result = run_full_comparison(
            ft_embeddings=ft_embeddings,
            base_embeddings=base_embeddings,
            true_labels=true_labels,
            raw_docs=raw_docs,
            artifacts_dir=tmp_dir,
        )

        # --- Check returned dict keys ---
        expected_keys = {
            "optimal_k",
            "comparison_table",
            "top_terms",
            "per_cluster_purity",
            "overall_purity",
            "paths",
        }
        assert expected_keys == set(result.keys()), (
            f"Missing or extra keys: {set(result.keys()) ^ expected_keys}"
        )

        # optimal_k is a positive integer
        assert isinstance(result["optimal_k"], int)
        assert result["optimal_k"] > 0

        # comparison_table is a DataFrame with 2 rows
        import pandas as pd
        assert isinstance(result["comparison_table"], pd.DataFrame)
        assert result["comparison_table"].shape[0] == 2

        # per_cluster_purity is a dict of floats
        assert isinstance(result["per_cluster_purity"], dict)

        # overall_purity is a float in [0, 1]
        assert isinstance(result["overall_purity"], float)
        assert 0.0 <= result["overall_purity"] <= 1.0

        # --- Check artifact files created ---
        expected_files = [
            os.path.join(tmp_dir, "metrics_table.csv"),
            os.path.join(tmp_dir, "kmeans_model.pkl"),
            os.path.join(tmp_dir, "cluster_labels.npy"),
            os.path.join(tmp_dir, "plots", "cluster_visualization.png"),
            os.path.join(tmp_dir, "plots", "cluster_histogram.png"),
        ]

        for fpath in expected_files:
            assert os.path.isfile(fpath), f"Expected artifact not found: {fpath}"
