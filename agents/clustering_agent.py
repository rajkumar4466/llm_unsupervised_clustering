"""
ClusteringAgent — CrewAI agent with @tool wrappers around Phase 3 clustering tools.

The agent runs via Crew.kickoff() inside the LangGraph clustering_node.
Artifact validation (file existence check) happens in the LangGraph node AFTER
kickoff(), not inside the agent itself — this prevents false positives from
CrewAI hallucination (Research Pitfall 5).

Exports:
  - create_clustering_agent() -> Agent
  - create_clustering_task(agent, state) -> Task
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from crewai import Agent, Task
from crewai.tools import tool

from tools.clustering import run_k_sweep, fit_and_save_kmeans


# ---------------------------------------------------------------------------
# CrewAI @tool wrappers
# ---------------------------------------------------------------------------

@tool("run_kmeans_sweep_tool")
def run_kmeans_sweep_tool(
    embeddings_path: str,
    true_labels_path: str,
    k_min: int = 5,
    k_max: int = 30,
) -> str:
    """Run a K-Means sweep from k_min to k_max and return metrics + optimal K.

    Loads embeddings and true_labels from .npy files, calls run_k_sweep,
    and selects the optimal K by maximising ARI (most reliable for K selection
    on 20 Newsgroups — silhouette is biased toward K=5-8).

    Args:
        embeddings_path:  Path to L2-normalized embeddings .npy file.
        true_labels_path: Path to ground-truth integer labels .npy file.
        k_min:            Lower bound of K sweep range (inclusive). Default 5.
        k_max:            Upper bound of K sweep range (inclusive). Default 30.

    Returns:
        JSON string with keys:
          - optimal_k (int): K with highest ARI
          - best_ari (float)
          - best_nmi (float)
          - best_silhouette (float)
          - metrics (list[dict]): full K-sweep result list
    """
    embeddings = np.load(embeddings_path)
    true_labels = np.load(true_labels_path)

    results = run_k_sweep(embeddings, true_labels, k_range=range(k_min, k_max + 1))
    best = max(results, key=lambda x: x["ari"])

    return json.dumps({
        "optimal_k": best["k"],
        "best_ari": best["ari"],
        "best_nmi": best["nmi"],
        "best_silhouette": best["silhouette"],
        "metrics": results,
    })


@tool("fit_final_kmeans_tool")
def fit_final_kmeans_tool(
    embeddings_path: str,
    optimal_k: int,
    save_path: str,
) -> str:
    """Fit a final K-Means model at optimal_k and save it to disk.

    Loads embeddings from .npy file, calls fit_and_save_kmeans, and returns
    the paths of the saved artifacts.

    Args:
        embeddings_path: Path to L2-normalized embeddings .npy file.
        optimal_k:       Number of clusters to use (from K sweep).
        save_path:       File path for the .pkl model output.

    Returns:
        JSON string with keys:
          - kmeans_model_path (str): path to saved .pkl file
          - cluster_labels_path (str): path to saved cluster labels .npy file
          - optimal_k (int): number of clusters used
    """
    embeddings = np.load(embeddings_path)

    # Ensure parent directory exists
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    km = fit_and_save_kmeans(embeddings, optimal_k, save_path)

    # fit_and_save_kmeans saves labels alongside the model at <stem>_labels.npy
    labels_path = str(Path(save_path).parent / f"{Path(save_path).stem}_labels.npy")

    return json.dumps({
        "kmeans_model_path": save_path,
        "cluster_labels_path": labels_path,
        "optimal_k": optimal_k,
    })


# ---------------------------------------------------------------------------
# Agent + Task factories
# ---------------------------------------------------------------------------

def create_clustering_agent() -> Agent:
    """Create the CrewAI ClusteringAgent with K-sweep and model-fitting tools.

    Returns:
        Agent with role='Clustering Specialist', tools=[run_kmeans_sweep_tool,
        fit_final_kmeans_tool], verbose=True.
    """
    return Agent(
        role="Clustering Specialist",
        goal=(
            "Run K-Means sweeps to discover the optimal number of clusters in "
            "text embeddings, then fit and persist the final KMeans model."
        ),
        backstory=(
            "Expert in unsupervised text clustering. Always selects optimal K by "
            "maximising ARI (not silhouette) because ARI aligns with ground truth "
            "on 20 Newsgroups. Knows that silhouette is biased toward K=5-8 and "
            "cannot be trusted for K selection alone."
        ),
        tools=[run_kmeans_sweep_tool, fit_final_kmeans_tool],
        verbose=True,
    )


def create_clustering_task(agent: Agent, state: dict) -> Task:
    """Create the CrewAI Task for the ClusteringAgent.

    The task instructs the agent to:
      1. Run a K sweep on the fine-tuned embeddings.
      2. Fit and save the final KMeans model at the optimal K.

    Args:
        agent: The ClusteringAgent created by create_clustering_agent().
        state: PipelineState dict (or equivalent) with path fields:
               finetuned_embeddings_path, true_labels_path, drive_path.

    Returns:
        Task with a full description referencing state paths.
    """
    drive_path = state.get("drive_path", "artifacts")
    embeddings_path = state.get("finetuned_embeddings_path", os.path.join(drive_path, "finetuned_embeddings.npy"))
    true_labels_path = state.get("true_labels_path", os.path.join(drive_path, "true_labels.npy"))
    kmeans_save_path = os.path.join(drive_path, "kmeans_model.pkl")

    return Task(
        description=(
            f"Perform the full K-Means clustering analysis in two steps:\n\n"
            f"Step 1: Run a K sweep from K=5 to K=30 on the fine-tuned embeddings.\n"
            f"  - embeddings_path: {embeddings_path}\n"
            f"  - true_labels_path: {true_labels_path}\n"
            f"  - Use run_kmeans_sweep_tool to get the sweep results and optimal K.\n\n"
            f"Step 2: Fit the final KMeans model at the optimal K.\n"
            f"  - embeddings_path: {embeddings_path}\n"
            f"  - optimal_k: (use the optimal_k from Step 1)\n"
            f"  - save_path: {kmeans_save_path}\n"
            f"  - Use fit_final_kmeans_tool to fit and save the model.\n\n"
            f"Return a JSON dict with:\n"
            f"  - optimal_k (int)\n"
            f"  - kmeans_model_path (str)\n"
            f"  - cluster_labels_path (str)\n"
            f"  - metrics (list of per-K dicts with silhouette, ari, nmi, inertia)"
        ),
        expected_output=(
            'JSON string with keys: optimal_k, kmeans_model_path, cluster_labels_path, '
            'metrics. Example: {"optimal_k": 20, "kmeans_model_path": "/artifacts/kmeans_model.pkl", '
            '"cluster_labels_path": "/artifacts/kmeans_model_labels.npy", "metrics": [...]}'
        ),
        agent=agent,
    )
