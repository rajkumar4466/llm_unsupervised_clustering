"""
embedding_node — LangGraph node wrapping EmbeddingAgent for embedding artifact validation.

Architecture: This node is called AFTER the user has manually run the Colab
embedding_extraction.ipynb notebook on T4. The actual embedding extraction does
NOT happen here. This node validates that the notebook produced both .npy files
at known Drive paths, then updates PipelineState with the verified paths and shapes.

CRITICAL: validate_embedding_artifacts() is the ground truth, not Crew.kickoff()
output. This guards against CrewAI bug #3154 where agents hallucinate tool
execution for operations that should take 20-30 minutes but complete in <1 second.

PREREQUISITE: fine_tuning_complete must be True in state. Embedding extraction
requires a LoRA checkpoint to exist; running this node without prior fine-tuning
indicates incorrect graph ordering.

Exports:
    embedding_node(state: PipelineState) -> dict
"""

import os
from pathlib import Path

from crewai import Crew

from agents.embedding_agent import (
    create_embedding_agent,
    create_embedding_task,
    validate_embedding_artifacts,
)
from graph.state import PipelineState

# ---------------------------------------------------------------------------
# Drive artifact path constants
# ---------------------------------------------------------------------------
# Default Drive base path — override via DRIVE_BASE_PATH environment variable
# or set drive_path in PipelineState at graph.invoke() time.
_DEFAULT_DRIVE_BASE = "/content/drive/MyDrive/llm_clustering"

# Embedding file names: produced by embedding_extraction.ipynb
_FINETUNED_EMBEDDINGS_FILE = "finetuned_embeddings.npy"
_BASE_EMBEDDINGS_FILE = "base_embeddings.npy"


def _get_embedding_paths(state: PipelineState) -> tuple[str, str]:
    """Resolve Drive embedding artifact paths from state or environment.

    Priority:
        1. state["drive_path"] if present (set at graph.invoke() time)
        2. DRIVE_BASE_PATH environment variable
        3. _DEFAULT_DRIVE_BASE constant

    Args:
        state: Current PipelineState dict.

    Returns:
        Tuple of (finetuned_path, base_path) as strings.
    """
    base = (
        state.get("drive_path")
        or os.environ.get("DRIVE_BASE_PATH")
        or _DEFAULT_DRIVE_BASE
    )
    finetuned_path = str(Path(base) / _FINETUNED_EMBEDDINGS_FILE)
    base_path = str(Path(base) / _BASE_EMBEDDINGS_FILE)
    return finetuned_path, base_path


def embedding_node(state: PipelineState) -> dict:
    """LangGraph node that validates embedding artifacts via EmbeddingAgent.

    Wraps the CrewAI EmbeddingAgent in a Crew, calls kickoff(), then
    INDEPENDENTLY validates artifacts via validate_embedding_artifacts().
    Never trusts crew output as confirmation — only Path.exists() and
    np.load(mmap_mode='r') shape checks count.

    Prerequisite check: state["fine_tuning_complete"] must be True.
    Embedding extraction requires a LoRA checkpoint. If fine_tuning_complete
    is not set, the node returns an error rather than running the agent —
    incorrect graph ordering should surface as an explicit error, not a
    silent artifact-not-found failure.

    Args:
        state: Current PipelineState dict. Reads:
            - fine_tuning_complete (required): must be True before proceeding.
            - drive_path (optional): base path for Drive artifact resolution.

    Returns:
        State update dict. On success:
            {
                "finetuned_embeddings_path": str,   # Validated .npy path
                "base_embeddings_path": str,        # Validated .npy path
                "embedding_shape": tuple,           # (n_samples, hidden_dim)
                "error": None,
            }
        On prerequisite failure:
            {
                "error": str,  # Indicates fine_tuning_complete is not True
            }
        On validation failure:
            {
                "error": str,  # Human-readable failure message with missing paths
            }
    """
    # Step 0: Prerequisite check — embedding extraction requires LoRA checkpoint
    if not state.get("fine_tuning_complete"):
        return {
            "error": (
                "embedding_node requires fine_tuning_complete=True in state. "
                "Run fine_tune_node (and verify fine_tuning.ipynb completed on Colab T4) "
                "before running embedding_node."
            )
        }

    finetuned_path, base_path = _get_embedding_paths(state)

    # Step 1: Run the CrewAI agent (orchestration narrative — not ground truth)
    agent = create_embedding_agent()
    task = create_embedding_task(
        agent=agent,
        finetuned_path=finetuned_path,
        base_path=base_path,
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=True)
    crew.kickoff()

    # Step 2: INDEPENDENTLY validate artifacts — never trust crew output
    # (Guards against CrewAI bug #3154: agents hallucinate tool execution)
    result = validate_embedding_artifacts(
        finetuned_path=finetuned_path,
        base_path=base_path,
    )

    if not result["valid"]:
        error_msg = (
            f"EmbeddingAgent validation failed: {result['errors']}. "
            f"Ensure embedding_extraction.ipynb completed successfully on Colab T4 "
            f"and both .npy files were saved to Drive at: "
            f"{finetuned_path} and {base_path}"
        )
        return {"error": error_msg}

    return {
        "finetuned_embeddings_path": finetuned_path,
        "base_embeddings_path": base_path,
        "embedding_shape": result["finetuned_shape"],
        "error": None,
    }
