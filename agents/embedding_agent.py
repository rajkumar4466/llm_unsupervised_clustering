"""
EmbeddingAgent — CrewAI agent definition for embedding artifact validation.

Architecture: Agents in Phase 2 are thin artifact-validation shells. The actual
embedding extraction runs in a Colab T4 notebook (extracting mean-pooled hidden
states from base and fine-tuned Mistral-7B). This agent validates that both
.npy embedding files exist at known Drive paths and have matching shapes before
the LangGraph node marks the step complete.

CRITICAL: validate_embedding_artifacts() is the ground truth. LangGraph nodes
MUST call it independently of Crew.kickoff() output — never trust agent text
output alone (CrewAI bug #3154).

Embeddings use np.load(path, mmap_mode='r') to check shape WITHOUT loading
full arrays into memory (a 3K x 4096 float32 matrix is ~48MB — never load
into LangGraph orchestrator memory, only load in Colab where GPU is present).

Exports:
    create_embedding_agent() -> crewai.Agent
    create_embedding_task(agent, finetuned_path, base_path) -> crewai.Task
    validate_embedding_artifacts(finetuned_path, base_path) -> dict
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from crewai import Agent, Task

from graph.state import PipelineState


def create_embedding_agent() -> Agent:
    """Create and return the CrewAI EmbeddingAgent.

    The agent validates that base and fine-tuned embedding .npy files exist
    on Drive with correct shapes. It is an artifact-validation coordinator,
    not an LLM reasoning loop — it has no tools and delegates ground-truth
    verification to validate_embedding_artifacts().

    Returns:
        crewai.Agent configured as Embedding Extraction Coordinator.
    """
    return Agent(
        role="Embedding Extraction Coordinator",
        goal=(
            "Validate that base and fine-tuned embedding .npy files exist on "
            "Drive with correct shapes. Confirm that both arrays have the same "
            "number of samples and hidden dimension (n_samples, hidden_dim), "
            "and that the fine-tuned embeddings show non-zero variance (std > 0.01 "
            "confirms no representation collapse)."
        ),
        backstory=(
            "Oversees embedding extraction from Mistral-7B on Colab T4. Expert "
            "at verifying that both base-model and fine-tuned embeddings are "
            "correctly extracted and saved as numpy arrays. Knows that matching "
            "shapes between base and fine-tuned arrays is required for downstream "
            "comparison, and that embedding variance below 0.01 indicates "
            "contrastive collapse (all embeddings converged to the same vector)."
        ),
        tools=[],  # No LLM tools — pure artifact validation via validate_embedding_artifacts()
        max_iter=3,
        verbose=True,
    )


def create_embedding_task(
    agent: Agent,
    finetuned_path: str,
    base_path: str,
) -> Task:
    """Create a CrewAI Task for embedding artifact validation.

    The task description instructs the agent to check that both .npy files
    exist and have matching shapes. The LangGraph node MUST independently call
    validate_embedding_artifacts() — never rely on this task's output string.

    Args:
        agent: The EmbeddingAgent from create_embedding_agent().
        finetuned_path: Drive path to the fine-tuned embeddings .npy file.
                        Extracted from Mistral-7B with LoRA adapters enabled.
        base_path: Drive path to the base model embeddings .npy file.
                   Extracted from Mistral-7B with LoRA disabled via
                   model.disable_adapter() context manager.

    Returns:
        crewai.Task for embedding artifact validation.
    """
    return Task(
        description=(
            f"Verify that embedding extraction completed successfully by checking "
            f"both .npy embedding files at their expected Drive paths:\n\n"
            f"1. Fine-tuned embeddings file exists: {finetuned_path}\n"
            f"   (Extracted from Mistral-7B with LoRA adapters enabled)\n\n"
            f"2. Base model embeddings file exists: {base_path}\n"
            f"   (Extracted from Mistral-7B with LoRA disabled via "
            f"model.disable_adapter() context manager)\n\n"
            f"3. Both arrays have the same shape (n_samples, hidden_dim)\n"
            f"   Verify shapes match — mismatched shapes indicate only one "
            f"extraction pass completed successfully.\n\n"
            f"Report the array shapes if both files exist and shapes match. "
            f"List specific issues (missing file, shape mismatch) if checks fail."
        ),
        expected_output=(
            f"Both embedding files verified. Shape: (n_samples, hidden_dim) where "
            f"n_samples and hidden_dim match between fine-tuned and base arrays. "
            f"Files: {finetuned_path} and {base_path}."
        ),
        agent=agent,
    )


def validate_embedding_artifacts(
    finetuned_path: str,
    base_path: str,
) -> dict:
    """Validate that embedding .npy files exist with matching shapes.

    Pure Python validation function — no CrewAI dependency. This is the
    ground truth that LangGraph nodes must call independently of agent output.

    Uses np.load(path, mmap_mode='r') to inspect .npy shape WITHOUT loading
    the full array into memory (avoids pulling 48MB+ arrays into the local
    orchestrator process — embeddings should only be loaded in Colab on GPU).

    Args:
        finetuned_path: Drive path to the fine-tuned embeddings .npy file.
        base_path: Drive path to the base model embeddings .npy file.

    Returns:
        dict with keys:
            valid (bool): True only if BOTH files exist AND shapes match.
            finetuned_shape (tuple | None): Shape of finetuned array, or None if missing.
            base_shape (tuple | None): Shape of base array, or None if missing.
            errors (list[str]): List of error messages. Empty when valid=True.

    Example (nonexistent paths):
        >>> result = validate_embedding_artifacts('/nonexistent.npy', '/nonexistent.npy')
        >>> result['valid']
        False
        >>> len(result['errors']) > 0
        True
    """
    errors = []
    finetuned_shape = None
    base_shape = None

    finetuned = Path(finetuned_path)
    base = Path(base_path)

    # Check 1: Fine-tuned embeddings file
    if not finetuned.exists():
        errors.append(
            f"Fine-tuned embeddings file not found: {finetuned_path} "
            f"(Colab embedding extraction notebook may not have completed)"
        )
    else:
        try:
            # mmap_mode='r' reads the header only — does NOT load full array into memory
            arr = np.load(finetuned_path, mmap_mode="r")
            finetuned_shape = arr.shape
            if len(finetuned_shape) != 2:
                errors.append(
                    f"Fine-tuned embeddings have unexpected shape {finetuned_shape} "
                    f"(expected 2D array: (n_samples, hidden_dim))"
                )
        except Exception as e:
            errors.append(
                f"Failed to read fine-tuned embeddings file {finetuned_path}: {e}"
            )

    # Check 2: Base model embeddings file
    if not base.exists():
        errors.append(
            f"Base model embeddings file not found: {base_path} "
            f"(Colab embedding extraction notebook may not have run base-model pass)"
        )
    else:
        try:
            arr = np.load(base_path, mmap_mode="r")
            base_shape = arr.shape
            if len(base_shape) != 2:
                errors.append(
                    f"Base embeddings have unexpected shape {base_shape} "
                    f"(expected 2D array: (n_samples, hidden_dim))"
                )
        except Exception as e:
            errors.append(
                f"Failed to read base embeddings file {base_path}: {e}"
            )

    # Check 3: Shapes must match (same n_samples and hidden_dim)
    if finetuned_shape is not None and base_shape is not None:
        if finetuned_shape != base_shape:
            errors.append(
                f"Shape mismatch between fine-tuned {finetuned_shape} and "
                f"base {base_shape} embeddings — both extraction passes must "
                f"run on the same dataset to produce comparable embeddings"
            )

    return {
        "valid": len(errors) == 0,
        "finetuned_shape": finetuned_shape,
        "base_shape": base_shape,
        "errors": errors,
    }
