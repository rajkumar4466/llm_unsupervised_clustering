"""
LangGraph workflow for the LLM unsupervised clustering pipeline.

Nodes:
  - data_prep:     Phase 1 — data preparation (DataPrepAgent or stub)
  - clustering:    Phase 3 — K-Means sweep + model fitting (ClusteringAgent)
  - analysis:      Phase 3 — visualization + topic extraction (AnalysisAgent)

Artifact validation pattern (Research Pitfall 5):
  LangGraph nodes validate that artifact files EXIST ON DISK *after* Crew.kickoff()
  returns. This prevents CrewAI hallucination — agents may report success without
  actually calling the underlying tools.
"""

import json
import os
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from graph.state import PipelineState


# ---------------------------------------------------------------------------
# Phase 1 stub (replaced by real DataPrepAgent in production)
# ---------------------------------------------------------------------------

def _stub_data_prep(state: PipelineState) -> dict:
    """Stub data_prep node — returns placeholder paths for scaffold smoke testing.

    Replace this with the real run_data_prep() from agents/data_prep_agent.py
    when wiring the full Phase 1 pipeline.
    """
    return {
        "corpus_path": "stub",
        "contrastive_pairs_path": "stub",
        "true_labels_path": "stub",
        "hf_dataset_pushed": False,
    }


# ---------------------------------------------------------------------------
# Phase 3: clustering_node
# ---------------------------------------------------------------------------

def clustering_node(state: PipelineState) -> dict:
    """LangGraph node: run K-Means sweep and fit final model via ClusteringAgent.

    Creates a CrewAI Crew with ClusteringAgent and ClusteringTask, runs kickoff(),
    parses the result JSON, then VALIDATES that the artifact files (KMeans model
    .pkl and cluster labels .npy) actually exist on disk before returning state
    updates. Raises AssertionError if any artifact is missing (Research Pitfall 5).

    Args:
        state: PipelineState with finetuned_embeddings_path, true_labels_path,
               and drive_path set.

    Returns:
        dict with keys: kmeans_model_path, cluster_labels_path, optimal_k,
        metrics_table_path (optional — may be None if comparison not run).

    Raises:
        AssertionError: if KMeans model or cluster labels file does not exist
                        after crew execution.
    """
    from crewai import Crew
    from agents.clustering_agent import create_clustering_agent, create_clustering_task

    agent = create_clustering_agent()
    task = create_clustering_task(agent, state)
    crew = Crew(agents=[agent], tasks=[task])
    result = crew.kickoff()

    # Parse result — try json_dict first, fall back to raw JSON string
    parsed = None
    if result.tasks_output and result.tasks_output[-1].json_dict is not None:
        parsed = result.tasks_output[-1].json_dict
    else:
        try:
            parsed = json.loads(result.raw)
        except (json.JSONDecodeError, AttributeError):
            parsed = {}

    drive_path = state.get("drive_path", "artifacts")
    kmeans_model_path = parsed.get(
        "kmeans_model_path", os.path.join(drive_path, "kmeans_model.pkl")
    )
    cluster_labels_path = parsed.get(
        "cluster_labels_path", os.path.join(drive_path, "kmeans_model_labels.npy")
    )
    optimal_k = parsed.get("optimal_k")

    # CRITICAL: Validate artifacts exist on disk (prevents CrewAI hallucination)
    assert Path(kmeans_model_path).exists(), (
        f"ClusteringAgent completed but KMeans model file is missing: {kmeans_model_path}"
    )
    assert Path(cluster_labels_path).exists(), (
        f"ClusteringAgent completed but cluster labels file is missing: {cluster_labels_path}"
    )

    return {
        "kmeans_model_path": kmeans_model_path,
        "cluster_labels_path": cluster_labels_path,
        "optimal_k": optimal_k,
        "metrics_table_path": None,  # Full comparison table produced in analysis_node if needed
    }


# ---------------------------------------------------------------------------
# Phase 3: analysis_node
# ---------------------------------------------------------------------------

def analysis_node(state: PipelineState) -> dict:
    """LangGraph node: generate visualizations and extract topics via AnalysisAgent.

    Creates a CrewAI Crew with AnalysisAgent and AnalysisTask, runs kickoff(),
    parses the result JSON, then VALIDATES that the expected PNG artifacts exist
    on disk before returning state updates. Raises AssertionError if any artifact
    is missing (Research Pitfall 5).

    Args:
        state: PipelineState with cluster_labels_path, finetuned_embeddings_path,
               true_labels_path, corpus_path, and drive_path set.

    Returns:
        dict with keys: plots_dir, top_terms (JSON string), overall_purity.

    Raises:
        AssertionError: if cluster visualization or histogram PNG does not exist
                        after crew execution.
    """
    from crewai import Crew
    from agents.analysis_agent import create_analysis_agent, create_analysis_task

    agent = create_analysis_agent()
    task = create_analysis_task(agent, state)
    crew = Crew(agents=[agent], tasks=[task])
    result = crew.kickoff()

    # Parse result — try json_dict first, fall back to raw JSON string
    parsed = None
    if result.tasks_output and result.tasks_output[-1].json_dict is not None:
        parsed = result.tasks_output[-1].json_dict
    else:
        try:
            parsed = json.loads(result.raw)
        except (json.JSONDecodeError, AttributeError):
            parsed = {}

    drive_path = state.get("drive_path", "artifacts")
    plots_dir = os.path.join(drive_path, "plots")
    cluster_viz_path = parsed.get(
        "cluster_visualization_path",
        os.path.join(plots_dir, "cluster_visualization.png"),
    )
    cluster_histogram_path = parsed.get(
        "cluster_histogram_path",
        os.path.join(plots_dir, "cluster_histogram.png"),
    )
    top_terms = parsed.get("top_terms")
    overall_purity = parsed.get("overall_purity")

    # CRITICAL: Validate artifacts exist on disk (prevents CrewAI hallucination)
    assert Path(cluster_viz_path).exists(), (
        f"AnalysisAgent completed but cluster visualization is missing: {cluster_viz_path}"
    )
    assert Path(cluster_histogram_path).exists(), (
        f"AnalysisAgent completed but cluster histogram is missing: {cluster_histogram_path}"
    )

    return {
        "plots_dir": plots_dir,
        "top_terms": json.dumps(top_terms) if top_terms is not None else None,
        "overall_purity": overall_purity,
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(data_prep_fn=None):
    """Build and compile the LangGraph StateGraph.

    Args:
        data_prep_fn: Callable that accepts PipelineState and returns a dict of
                      state updates. Defaults to _stub_data_prep for testing.

    Returns:
        Compiled CompiledStateGraph ready for graph.invoke().
    """
    node_fn = data_prep_fn if data_prep_fn is not None else _stub_data_prep

    builder = StateGraph(PipelineState)
    builder.add_node("data_prep", node_fn)
    builder.add_node("clustering", clustering_node)
    builder.add_node("analysis", analysis_node)

    builder.add_edge(START, "data_prep")
    builder.add_edge("data_prep", "clustering")
    builder.add_edge("clustering", "analysis")
    builder.add_edge("analysis", END)

    return builder.compile()
