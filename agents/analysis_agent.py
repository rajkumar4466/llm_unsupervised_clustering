"""
AnalysisAgent — CrewAI agent with @tool wrappers around Phase 3 visualization
and topic extraction tools.

The agent runs via Crew.kickoff() inside the LangGraph analysis_node.
Artifact validation (file existence check) happens in the LangGraph node AFTER
kickoff(), not inside the agent itself — this prevents false positives from
CrewAI hallucination (Research Pitfall 5).

Exports:
  - create_analysis_agent() -> Agent
  - create_analysis_task(agent, state) -> Task
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from crewai import Agent, Task
from crewai.tools import tool

from tools.visualization import compute_projections, plot_cluster_grid, plot_cluster_histogram
from tools.topic_extraction import top_tfidf_terms_per_cluster, cluster_purity


# ---------------------------------------------------------------------------
# CrewAI @tool wrappers
# ---------------------------------------------------------------------------

@tool("compute_projections_tool")
def compute_projections_tool(embeddings_path: str) -> str:
    """Compute UMAP and t-SNE 2D projections of embeddings and save to disk.

    Loads embeddings from .npy file, calls compute_projections (UMAP with cosine
    metric + t-SNE with PCA pre-reduction), saves each projection as a .npy file
    alongside the embeddings.

    Args:
        embeddings_path: Path to L2-normalized embeddings .npy file.

    Returns:
        JSON string with keys:
          - umap_path (str): path to saved UMAP projections .npy
          - tsne_path (str): path to saved t-SNE projections .npy
    """
    embeddings = np.load(embeddings_path)
    X_umap, X_tsne = compute_projections(embeddings)

    base_dir = Path(embeddings_path).parent
    umap_path = str(base_dir / "umap_projections.npy")
    tsne_path = str(base_dir / "tsne_projections.npy")

    np.save(umap_path, X_umap)
    np.save(tsne_path, X_tsne)

    return json.dumps({
        "umap_path": umap_path,
        "tsne_path": tsne_path,
    })


@tool("plot_cluster_grid_tool")
def plot_cluster_grid_tool(
    umap_path: str,
    tsne_path: str,
    cluster_labels_path: str,
    true_labels_path: str,
    save_path: str,
) -> str:
    """Plot a 2x2 grid comparing discovered clusters vs true labels for UMAP and t-SNE.

    Loads UMAP projections, t-SNE projections, cluster labels, and true labels
    from .npy files, then calls plot_cluster_grid to produce a 2x2 matplotlib
    figure and saves it to save_path.

    Args:
        umap_path:           Path to UMAP projections .npy file, shape (n, 2).
        tsne_path:           Path to t-SNE projections .npy file, shape (n, 2).
        cluster_labels_path: Path to cluster label assignments .npy file.
        true_labels_path:    Path to ground-truth integer labels .npy file.
        save_path:           File path for the output PNG.

    Returns:
        JSON string with keys:
          - plot_path (str): path where the figure was saved
    """
    X_umap = np.load(umap_path)
    X_tsne = np.load(tsne_path)
    cluster_labels = np.load(cluster_labels_path)
    true_labels = np.load(true_labels_path)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plot_cluster_grid(X_umap, X_tsne, cluster_labels, true_labels, save_path)

    return json.dumps({"plot_path": save_path})


@tool("extract_topics_tool")
def extract_topics_tool(
    raw_docs_path: str,
    cluster_labels_path: str,
    n_terms: int = 10,
) -> str:
    """Extract top TF-IDF terms per cluster from raw text documents.

    Loads cluster labels from .npy file and raw documents from a JSON file
    (list of strings), then calls top_tfidf_terms_per_cluster.

    Args:
        raw_docs_path:       Path to JSON file containing list of raw text strings.
        cluster_labels_path: Path to cluster label assignments .npy file.
        n_terms:             Number of top TF-IDF terms to return per cluster. Default 10.

    Returns:
        JSON string mapping cluster_id (str) -> list of top term strings.
    """
    import json as _json
    with open(raw_docs_path) as f:
        raw_docs = _json.load(f)

    cluster_labels = np.load(cluster_labels_path)
    top_terms = top_tfidf_terms_per_cluster(raw_docs, cluster_labels, n_terms=n_terms)

    # Convert int keys to str for JSON serialization
    return json.dumps({str(k): v for k, v in top_terms.items()})


@tool("plot_histogram_tool")
def plot_histogram_tool(
    cluster_labels_path: str,
    true_labels_path: str,
    save_path: str,
) -> str:
    """Compute cluster purity and plot a document-count + purity histogram.

    Loads cluster labels and true labels from .npy files, computes per-cluster
    purity via cluster_purity, then calls plot_cluster_histogram to produce a
    side-by-side bar chart of document counts and purity scores.

    Args:
        cluster_labels_path: Path to cluster label assignments .npy file.
        true_labels_path:    Path to ground-truth integer labels .npy file.
        save_path:           File path for the output PNG.

    Returns:
        JSON string with keys:
          - plot_path (str): path where the figure was saved
          - overall_purity (float): weighted overall purity score
    """
    cluster_labels = np.load(cluster_labels_path)
    true_labels = np.load(true_labels_path)

    per_cluster_purity, overall_purity = cluster_purity(cluster_labels, true_labels)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plot_cluster_histogram(cluster_labels, per_cluster_purity, save_path)

    return json.dumps({
        "plot_path": save_path,
        "overall_purity": overall_purity,
    })


# ---------------------------------------------------------------------------
# Agent + Task factories
# ---------------------------------------------------------------------------

def create_analysis_agent() -> Agent:
    """Create the CrewAI AnalysisAgent with visualization and topic extraction tools.

    Returns:
        Agent with role='Analysis Specialist', tools=[compute_projections_tool,
        plot_cluster_grid_tool, extract_topics_tool, plot_histogram_tool], verbose=True.
    """
    return Agent(
        role="Analysis Specialist",
        goal=(
            "Generate UMAP/t-SNE visualizations, extract TF-IDF topic terms per cluster, "
            "and produce a purity histogram to interpret the discovered text clusters."
        ),
        backstory=(
            "Expert in unsupervised learning interpretation and visualization. Uses "
            "dimensionality reduction (UMAP with cosine metric, t-SNE with PCA pre-reduction) "
            "to expose cluster structure, then applies TF-IDF post-hoc to raw text for "
            "human-readable topic labels. Never uses embedding arrays with TF-IDF."
        ),
        tools=[
            compute_projections_tool,
            plot_cluster_grid_tool,
            extract_topics_tool,
            plot_histogram_tool,
        ],
        verbose=True,
    )


def create_analysis_task(agent: Agent, state: dict) -> Task:
    """Create the CrewAI Task for the AnalysisAgent.

    The task instructs the agent to:
      1. Compute UMAP + t-SNE projections for fine-tuned embeddings.
      2. Plot the 2x2 cluster grid visualization.
      3. Extract TF-IDF top terms per cluster.
      4. Plot the cluster purity histogram.

    Args:
        agent: The AnalysisAgent created by create_analysis_agent().
        state: PipelineState dict (or equivalent) with path fields:
               finetuned_embeddings_path, cluster_labels_path, true_labels_path,
               drive_path, corpus_path.

    Returns:
        Task with a full description referencing state paths.
    """
    drive_path = state.get("drive_path", "artifacts")
    embeddings_path = state.get(
        "finetuned_embeddings_path", os.path.join(drive_path, "finetuned_embeddings.npy")
    )
    cluster_labels_path = state.get(
        "cluster_labels_path", os.path.join(drive_path, "kmeans_model_labels.npy")
    )
    true_labels_path = state.get("true_labels_path", os.path.join(drive_path, "true_labels.npy"))
    raw_docs_path = state.get("corpus_path", os.path.join(drive_path, "corpus.json"))

    plots_dir = os.path.join(drive_path, "plots")
    cluster_viz_path = os.path.join(plots_dir, "cluster_visualization.png")
    histogram_path = os.path.join(plots_dir, "cluster_histogram.png")

    return Task(
        description=(
            f"Perform the full Phase 3 visualization and topic analysis in four steps:\n\n"
            f"Step 1: Compute UMAP and t-SNE projections.\n"
            f"  - embeddings_path: {embeddings_path}\n"
            f"  - Use compute_projections_tool — saves umap_projections.npy and "
            f"tsne_projections.npy alongside the embeddings.\n\n"
            f"Step 2: Plot the 2x2 cluster grid.\n"
            f"  - umap_path: (umap_path from Step 1)\n"
            f"  - tsne_path: (tsne_path from Step 1)\n"
            f"  - cluster_labels_path: {cluster_labels_path}\n"
            f"  - true_labels_path: {true_labels_path}\n"
            f"  - save_path: {cluster_viz_path}\n"
            f"  - Use plot_cluster_grid_tool.\n\n"
            f"Step 3: Extract TF-IDF top terms per cluster.\n"
            f"  - raw_docs_path: {raw_docs_path}\n"
            f"  - cluster_labels_path: {cluster_labels_path}\n"
            f"  - Use extract_topics_tool.\n\n"
            f"Step 4: Plot the cluster purity histogram.\n"
            f"  - cluster_labels_path: {cluster_labels_path}\n"
            f"  - true_labels_path: {true_labels_path}\n"
            f"  - save_path: {histogram_path}\n"
            f"  - Use plot_histogram_tool.\n\n"
            f"Return a JSON dict with:\n"
            f"  - umap_path (str)\n"
            f"  - tsne_path (str)\n"
            f"  - cluster_visualization_path (str)\n"
            f"  - cluster_histogram_path (str)\n"
            f"  - top_terms (dict mapping cluster_id -> list of terms)\n"
            f"  - overall_purity (float)"
        ),
        expected_output=(
            'JSON string with keys: umap_path, tsne_path, cluster_visualization_path, '
            'cluster_histogram_path, top_terms, overall_purity. Example: '
            '{"umap_path": "/artifacts/umap_projections.npy", '
            '"tsne_path": "/artifacts/tsne_projections.npy", '
            '"cluster_visualization_path": "/artifacts/plots/cluster_visualization.png", '
            '"cluster_histogram_path": "/artifacts/plots/cluster_histogram.png", '
            '"top_terms": {"0": ["word1", "word2"], "1": ["word3", "word4"]}, '
            '"overall_purity": 0.72}'
        ),
        agent=agent,
    )
