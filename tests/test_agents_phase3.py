"""
Tests for Phase 3 agent creation and LangGraph node execution.

All tests mock CrewAI (no actual LLM calls) to validate:
  - Node returns expected PipelineState keys
  - Artifact validation raises AssertionError when files are missing
  - Agent and task factory functions return correct CrewAI types

Strategy:
  - Crew.kickoff() is patched to return a synthetic CrewOutput object.
  - Artifact files are created in a tmpdir so validation passes.
  - For the missing-artifact tests, the synthetic paths point to non-existent files.
  - OPENAI_API_KEY is set to a placeholder so CrewAI Agent can be instantiated
    without real credentials (the LLM is never actually called in these tests).
"""
from __future__ import annotations

import json
import os

# Set a placeholder API key so CrewAI Agent can be instantiated in tests
# without real credentials. The LLM is never called — Crew.kickoff() is
# mocked to return synthetic output.
os.environ.setdefault("OPENAI_API_KEY", "test-placeholder-key")

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pytest
from sklearn.cluster import KMeans

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_crew_output(raw_dict: dict):
    """Build a minimal synthetic CrewOutput-like object.

    Simulates the two access patterns used in the nodes:
      result.tasks_output[-1].json_dict  -> None (force raw fallback)
      result.raw                          -> JSON string
    """
    task_out = SimpleNamespace(json_dict=None)
    return SimpleNamespace(
        tasks_output=[task_out],
        raw=json.dumps(raw_dict),
    )


# ---------------------------------------------------------------------------
# Agent/Task factory tests
# ---------------------------------------------------------------------------

class TestAgentFactories:
    def test_clustering_agent_is_crewai_agent(self):
        """create_clustering_agent() returns a CrewAI Agent instance."""
        from crewai import Agent
        from agents.clustering_agent import create_clustering_agent

        agent = create_clustering_agent()
        assert isinstance(agent, Agent)
        assert agent.role == "Clustering Specialist"

    def test_clustering_agent_has_two_tools(self):
        """ClusteringAgent is configured with exactly 2 tools."""
        from agents.clustering_agent import create_clustering_agent

        agent = create_clustering_agent()
        assert len(agent.tools) == 2

    def test_clustering_task_references_state_paths(self):
        """create_clustering_task() description includes state embeddings path."""
        from crewai import Agent, Task
        from agents.clustering_agent import create_clustering_agent, create_clustering_task

        agent = create_clustering_agent()
        state = {
            "drive_path": "/tmp/test_artifacts",
            "finetuned_embeddings_path": "/tmp/test_artifacts/ft_emb.npy",
            "true_labels_path": "/tmp/test_artifacts/labels.npy",
        }
        task = create_clustering_task(agent, state)
        assert isinstance(task, Task)
        assert "/tmp/test_artifacts/ft_emb.npy" in task.description

    def test_analysis_agent_is_crewai_agent(self):
        """create_analysis_agent() returns a CrewAI Agent instance."""
        from crewai import Agent
        from agents.analysis_agent import create_analysis_agent

        agent = create_analysis_agent()
        assert isinstance(agent, Agent)
        assert agent.role == "Analysis Specialist"

    def test_analysis_agent_has_four_tools(self):
        """AnalysisAgent is configured with exactly 4 tools."""
        from agents.analysis_agent import create_analysis_agent

        agent = create_analysis_agent()
        assert len(agent.tools) == 4

    def test_analysis_task_references_state_paths(self):
        """create_analysis_task() description includes state paths."""
        from crewai import Task
        from agents.analysis_agent import create_analysis_agent, create_analysis_task

        agent = create_analysis_agent()
        state = {
            "drive_path": "/tmp/test_artifacts",
            "finetuned_embeddings_path": "/tmp/test_artifacts/ft_emb.npy",
            "cluster_labels_path": "/tmp/test_artifacts/labels.npy",
            "true_labels_path": "/tmp/test_artifacts/true_labels.npy",
            "corpus_path": "/tmp/test_artifacts/corpus.json",
        }
        task = create_analysis_task(agent, state)
        assert isinstance(task, Task)
        assert "/tmp/test_artifacts/ft_emb.npy" in task.description


# ---------------------------------------------------------------------------
# clustering_node tests
# ---------------------------------------------------------------------------

class TestClusteringNode:
    def test_clustering_node_returns_expected_keys(self, tmp_path):
        """clustering_node returns dict with kmeans_model_path, cluster_labels_path, optimal_k."""
        from graph.workflow import clustering_node

        # Create real artifact files so validation passes
        kmeans_model_path = str(tmp_path / "kmeans_model.pkl")
        cluster_labels_path = str(tmp_path / "kmeans_model_labels.npy")

        km = KMeans(n_clusters=3, n_init="auto", random_state=42)
        km.fit(np.random.rand(30, 4))
        joblib.dump(km, kmeans_model_path)
        np.save(cluster_labels_path, km.labels_)

        fake_output = _make_fake_crew_output({
            "optimal_k": 3,
            "kmeans_model_path": kmeans_model_path,
            "cluster_labels_path": cluster_labels_path,
        })

        state = {"drive_path": str(tmp_path)}

        with patch("crewai.Crew.kickoff", return_value=fake_output):
            result = clustering_node(state)

        assert "kmeans_model_path" in result
        assert "cluster_labels_path" in result
        assert "optimal_k" in result
        assert result["optimal_k"] == 3
        assert result["kmeans_model_path"] == kmeans_model_path
        assert result["cluster_labels_path"] == cluster_labels_path

    def test_clustering_node_missing_artifact_raises(self, tmp_path):
        """clustering_node raises AssertionError when KMeans model file is missing."""
        from graph.workflow import clustering_node

        # Paths that do NOT exist on disk
        missing_model = str(tmp_path / "nonexistent_model.pkl")
        missing_labels = str(tmp_path / "nonexistent_labels.npy")

        fake_output = _make_fake_crew_output({
            "optimal_k": 5,
            "kmeans_model_path": missing_model,
            "cluster_labels_path": missing_labels,
        })

        state = {"drive_path": str(tmp_path)}

        with patch("crewai.Crew.kickoff", return_value=fake_output):
            with pytest.raises(AssertionError, match="KMeans model file is missing"):
                clustering_node(state)

    def test_clustering_node_missing_labels_raises(self, tmp_path):
        """clustering_node raises AssertionError when cluster labels file is missing."""
        from graph.workflow import clustering_node

        # Create model file but NOT labels file
        kmeans_model_path = str(tmp_path / "kmeans_model.pkl")
        km = KMeans(n_clusters=3, n_init="auto", random_state=42)
        km.fit(np.random.rand(30, 4))
        joblib.dump(km, kmeans_model_path)

        missing_labels = str(tmp_path / "nonexistent_labels.npy")

        fake_output = _make_fake_crew_output({
            "optimal_k": 3,
            "kmeans_model_path": kmeans_model_path,
            "cluster_labels_path": missing_labels,
        })

        state = {"drive_path": str(tmp_path)}

        with patch("crewai.Crew.kickoff", return_value=fake_output):
            with pytest.raises(AssertionError, match="cluster labels file is missing"):
                clustering_node(state)


# ---------------------------------------------------------------------------
# analysis_node tests
# ---------------------------------------------------------------------------

class TestAnalysisNode:
    def test_analysis_node_returns_expected_keys(self, tmp_path):
        """analysis_node returns dict with plots_dir, top_terms, overall_purity."""
        from graph.workflow import analysis_node

        # Create real PNG artifact files so validation passes
        plots_dir = tmp_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        cluster_viz = plots_dir / "cluster_visualization.png"
        cluster_hist = plots_dir / "cluster_histogram.png"
        cluster_viz.write_bytes(b"PNG")
        cluster_hist.write_bytes(b"PNG")

        fake_output = _make_fake_crew_output({
            "umap_path": str(tmp_path / "umap.npy"),
            "tsne_path": str(tmp_path / "tsne.npy"),
            "cluster_visualization_path": str(cluster_viz),
            "cluster_histogram_path": str(cluster_hist),
            "top_terms": {"0": ["word1", "word2"], "1": ["word3", "word4"]},
            "overall_purity": 0.72,
        })

        state = {"drive_path": str(tmp_path)}

        with patch("crewai.Crew.kickoff", return_value=fake_output):
            result = analysis_node(state)

        assert "plots_dir" in result
        assert "top_terms" in result
        assert "overall_purity" in result
        assert result["overall_purity"] == pytest.approx(0.72)
        # top_terms should be serialized as JSON string
        top_terms_parsed = json.loads(result["top_terms"])
        assert "0" in top_terms_parsed

    def test_analysis_node_missing_visualization_raises(self, tmp_path):
        """analysis_node raises AssertionError when cluster visualization PNG is missing."""
        from graph.workflow import analysis_node

        plots_dir = tmp_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        # Only create histogram, NOT the visualization
        cluster_hist = plots_dir / "cluster_histogram.png"
        cluster_hist.write_bytes(b"PNG")
        missing_viz = str(plots_dir / "cluster_visualization.png")  # does not exist

        fake_output = _make_fake_crew_output({
            "cluster_visualization_path": missing_viz,
            "cluster_histogram_path": str(cluster_hist),
            "top_terms": {},
            "overall_purity": 0.0,
        })

        state = {"drive_path": str(tmp_path)}

        with patch("crewai.Crew.kickoff", return_value=fake_output):
            with pytest.raises(AssertionError, match="cluster visualization is missing"):
                analysis_node(state)

    def test_analysis_node_missing_histogram_raises(self, tmp_path):
        """analysis_node raises AssertionError when cluster histogram PNG is missing."""
        from graph.workflow import analysis_node

        plots_dir = tmp_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        # Only create visualization, NOT histogram
        cluster_viz = plots_dir / "cluster_visualization.png"
        cluster_viz.write_bytes(b"PNG")
        missing_hist = str(plots_dir / "cluster_histogram.png")  # does not exist

        fake_output = _make_fake_crew_output({
            "cluster_visualization_path": str(cluster_viz),
            "cluster_histogram_path": missing_hist,
            "top_terms": {},
            "overall_purity": 0.0,
        })

        state = {"drive_path": str(tmp_path)}

        with patch("crewai.Crew.kickoff", return_value=fake_output):
            with pytest.raises(AssertionError, match="cluster histogram is missing"):
                analysis_node(state)


# ---------------------------------------------------------------------------
# PipelineState fields test
# ---------------------------------------------------------------------------

class TestPipelineStateFields:
    def test_pipeline_state_has_phase3_fields(self):
        """PipelineState TypedDict includes all required Phase 3 fields."""
        from graph.state import PipelineState

        annotations = PipelineState.__annotations__
        required_fields = [
            "kmeans_model_path",
            "cluster_labels_path",
            "optimal_k",
            "metrics_table_path",
            "plots_dir",
        ]
        for field in required_fields:
            assert field in annotations, f"PipelineState missing field: {field}"
