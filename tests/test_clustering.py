"""
Tests for tools/clustering.py and tools/topic_extraction.py.

Uses small synthetic data (sklearn make_blobs or hand-crafted strings) so
the full suite runs in <30 seconds without a GPU.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_blobs

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_SAMPLES = 100
N_CLUSTERS = 5
N_FEATURES = 10
RANDOM_STATE = 42


@pytest.fixture(scope="module")
def synthetic_data():
    """Small synthetic embedding array with known cluster structure."""
    X, y = make_blobs(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        centers=N_CLUSTERS,
        cluster_std=0.5,
        random_state=RANDOM_STATE,
    )
    # L2-normalise to mimic real embeddings
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / norms
    return X, y


# ---------------------------------------------------------------------------
# tools/clustering.py — run_k_sweep
# ---------------------------------------------------------------------------


class TestRunKSweep:
    def test_k_sweep_returns_correct_keys(self, synthetic_data):
        from tools.clustering import run_k_sweep

        X, y = synthetic_data
        results = run_k_sweep(X, y, k_range=range(3, 8))

        assert len(results) == 5, "Expected one result dict per K in range"
        required_keys = {"k", "silhouette", "ari", "nmi", "inertia"}
        for row in results:
            assert required_keys == set(row.keys()), (
                f"Missing keys: {required_keys - set(row.keys())}"
            )

    def test_k_sweep_optimal_by_ari(self, synthetic_data):
        """The K that maximises ARI should be close to the true cluster count."""
        from tools.clustering import run_k_sweep

        X, y = synthetic_data
        results = run_k_sweep(X, y, k_range=range(2, 12))
        optimal = max(results, key=lambda r: r["ari"])
        # Blobs are well-separated; ARI should peak at or near N_CLUSTERS
        assert abs(optimal["k"] - N_CLUSTERS) <= 2, (
            f"Optimal K by ARI ({optimal['k']}) is far from true K ({N_CLUSTERS})"
        )

    def test_k_sweep_k_values_match_range(self, synthetic_data):
        from tools.clustering import run_k_sweep

        X, y = synthetic_data
        k_range = range(5, 10)
        results = run_k_sweep(X, y, k_range=k_range)
        assert [r["k"] for r in results] == list(k_range)

    def test_k_sweep_metrics_are_floats(self, synthetic_data):
        from tools.clustering import run_k_sweep

        X, y = synthetic_data
        results = run_k_sweep(X, y, k_range=range(3, 6))
        for row in results:
            for key in ("silhouette", "ari", "nmi", "inertia"):
                assert isinstance(row[key], float), (
                    f"{key} should be float, got {type(row[key])}"
                )


# ---------------------------------------------------------------------------
# tools/clustering.py — fit_and_save_kmeans
# ---------------------------------------------------------------------------


class TestFitAndSaveKMeans:
    def test_fit_and_save_creates_files(self, synthetic_data, tmp_path):
        from tools.clustering import fit_and_save_kmeans

        X, y = synthetic_data
        model_path = str(tmp_path / "kmeans_model.pkl")
        km = fit_and_save_kmeans(X, N_CLUSTERS, model_path)

        assert Path(model_path).exists(), "Model .pkl file not created"
        labels_path = tmp_path / "kmeans_model_labels.npy"
        assert labels_path.exists(), "Labels .npy file not created"

    def test_fit_and_save_returns_kmeans(self, synthetic_data, tmp_path):
        from sklearn.cluster import KMeans

        from tools.clustering import fit_and_save_kmeans

        X, y = synthetic_data
        model_path = str(tmp_path / "kmeans_model2.pkl")
        km = fit_and_save_kmeans(X, N_CLUSTERS, model_path)

        assert isinstance(km, KMeans)
        assert km.n_clusters == N_CLUSTERS
        assert km.labels_.shape == (N_SAMPLES,)

    def test_fit_and_save_model_loadable(self, synthetic_data, tmp_path):
        """Saved model must be loadable and usable for inference."""
        import joblib

        from tools.clustering import fit_and_save_kmeans

        X, y = synthetic_data
        model_path = str(tmp_path / "kmeans_model3.pkl")
        fit_and_save_kmeans(X, N_CLUSTERS, model_path)

        km_loaded = joblib.load(model_path)
        preds = km_loaded.predict(X[:5])
        assert preds.shape == (5,)


# ---------------------------------------------------------------------------
# tools/clustering.py — compute_cluster_metrics
# ---------------------------------------------------------------------------


class TestComputeClusterMetrics:
    def test_compute_metrics_range(self, synthetic_data):
        """Silhouette in [-1,1], ARI in [-0.5,1], NMI in [0,1]."""
        from tools.clustering import compute_cluster_metrics, fit_and_save_kmeans
        import tempfile

        X, y = synthetic_data
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "km.pkl")
            km = fit_and_save_kmeans(X, N_CLUSTERS, model_path)
            metrics = compute_cluster_metrics(X, km.labels_, y)

        assert -1.0 <= metrics["silhouette"] <= 1.0
        assert -0.5 <= metrics["ari"] <= 1.0
        assert 0.0 <= metrics["nmi"] <= 1.0

    def test_compute_metrics_returns_three_keys(self, synthetic_data):
        from tools.clustering import compute_cluster_metrics, fit_and_save_kmeans
        import tempfile

        X, y = synthetic_data
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "km.pkl")
            km = fit_and_save_kmeans(X, N_CLUSTERS, model_path)
            metrics = compute_cluster_metrics(X, km.labels_, y)

        assert set(metrics.keys()) == {"silhouette", "ari", "nmi"}

    def test_perfect_labels_high_ari(self, synthetic_data):
        """If predicted == true, ARI should be 1.0 and NMI should be 1.0."""
        from tools.clustering import compute_cluster_metrics

        X, y = synthetic_data
        metrics = compute_cluster_metrics(X, y, y)
        assert metrics["ari"] == pytest.approx(1.0, abs=1e-6)
        assert metrics["nmi"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# tools/topic_extraction.py — top_tfidf_terms_per_cluster
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_docs_and_labels():
    """
    Two-topic corpus: 'space' cluster and 'politics' cluster.
    Labels are 0 for space docs and 1 for politics docs.
    """
    space_docs = [
        "astronaut rocket nasa orbit moon space shuttle launch satellite galaxy",
        "nasa space station mars orbit astronaut telescope planet galaxy launch",
        "rocket fuel orbit satellite nasa galaxy telescope mars astronaut station",
        "moon space telescope satellite launch galaxy nasa astronaut orbit planet",
        "mars orbit telescope space rocket nasa galaxy station moon shuttle",
    ] * 10  # 50 docs

    politics_docs = [
        "government parliament election president senate vote congress democracy law",
        "senate vote congress election law president government parliament democracy",
        "election president democracy vote senate congress government parliament law",
        "law government vote election senate president congress democracy parliament",
        "parliament congress president government senate law democracy vote election",
    ] * 10  # 50 docs

    raw_docs = space_docs + politics_docs
    labels = np.array([0] * 50 + [1] * 50, dtype=int)
    return raw_docs, labels


class TestTopTfidfTermsPerCluster:
    def test_tfidf_returns_correct_clusters(self, synthetic_docs_and_labels):
        from tools.topic_extraction import top_tfidf_terms_per_cluster

        raw_docs, labels = synthetic_docs_and_labels
        result = top_tfidf_terms_per_cluster(raw_docs, labels, n_terms=5)

        unique_clusters = set(labels.tolist())
        assert set(result.keys()) == unique_clusters, (
            "Result keys should match unique cluster IDs"
        )

    def test_tfidf_terms_are_strings(self, synthetic_docs_and_labels):
        from tools.topic_extraction import top_tfidf_terms_per_cluster

        raw_docs, labels = synthetic_docs_and_labels
        result = top_tfidf_terms_per_cluster(raw_docs, labels, n_terms=5)

        for cluster_id, terms in result.items():
            assert len(terms) > 0, f"Cluster {cluster_id} has no terms"
            for term in terms:
                assert isinstance(term, str), (
                    f"Term should be str, got {type(term)}: {term!r}"
                )

    def test_tfidf_returns_n_terms_per_cluster(self, synthetic_docs_and_labels):
        from tools.topic_extraction import top_tfidf_terms_per_cluster

        raw_docs, labels = synthetic_docs_and_labels
        n_terms = 5
        result = top_tfidf_terms_per_cluster(raw_docs, labels, n_terms=n_terms)

        for cluster_id, terms in result.items():
            assert len(terms) == n_terms, (
                f"Cluster {cluster_id}: expected {n_terms} terms, got {len(terms)}"
            )

    def test_tfidf_topic_separation(self, synthetic_docs_and_labels):
        """Space cluster top terms should not appear in politics cluster top terms."""
        from tools.topic_extraction import top_tfidf_terms_per_cluster

        raw_docs, labels = synthetic_docs_and_labels
        result = top_tfidf_terms_per_cluster(raw_docs, labels, n_terms=5)

        space_terms = set(result[0])
        politics_terms = set(result[1])
        overlap = space_terms & politics_terms
        # Well-separated topics should have minimal overlap in top-5 terms
        assert len(overlap) <= 2, (
            f"Too much overlap between cluster terms: {overlap}"
        )


# ---------------------------------------------------------------------------
# tools/topic_extraction.py — cluster_purity
# ---------------------------------------------------------------------------


class TestClusterPurity:
    def test_purity_perfect_clustering(self):
        """When cluster_labels == true_labels, overall purity should be 1.0."""
        from tools.topic_extraction import cluster_purity

        labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        per_cluster, overall = cluster_purity(labels, labels)
        assert overall == pytest.approx(1.0, abs=1e-6)

    def test_purity_range(self):
        """Overall purity must lie in [0, 1]."""
        from tools.topic_extraction import cluster_purity

        rng = np.random.default_rng(42)
        cluster_labels = rng.integers(0, 5, size=200)
        true_labels = rng.integers(0, 5, size=200)
        per_cluster, overall = cluster_purity(cluster_labels, true_labels)
        assert 0.0 <= overall <= 1.0

    def test_purity_returns_per_cluster_dict(self):
        from tools.topic_extraction import cluster_purity

        cluster_labels = np.array([0, 0, 1, 1, 2, 2])
        true_labels = np.array([0, 0, 1, 0, 2, 2])
        per_cluster, overall = cluster_purity(cluster_labels, true_labels)

        assert isinstance(per_cluster, dict)
        assert set(per_cluster.keys()) == {0, 1, 2}
        for k, purity in per_cluster.items():
            assert 0.0 <= purity <= 1.0

    def test_purity_known_values(self):
        """Validate purity computation against hand-calculated values."""
        from tools.topic_extraction import cluster_purity

        # Cluster 0: [0, 0, 1] → most common = 0 (2/3), purity = 0.667
        # Cluster 1: [1, 1, 1] → most common = 1 (3/3), purity = 1.0
        # Overall: (3 * 0.667 + 3 * 1.0) / 6 = (2 + 3) / 6 = 0.833
        cluster_labels = np.array([0, 0, 0, 1, 1, 1])
        true_labels = np.array([0, 0, 1, 1, 1, 1])
        per_cluster, overall = cluster_purity(cluster_labels, true_labels)

        assert per_cluster[0] == pytest.approx(2 / 3, abs=1e-6)
        assert per_cluster[1] == pytest.approx(1.0, abs=1e-6)
        assert overall == pytest.approx(5 / 6, abs=1e-6)
