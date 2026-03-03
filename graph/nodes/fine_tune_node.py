"""
fine_tune_node — LangGraph node wrapping FineTuneAgent for LoRA checkpoint validation.

Architecture: This node is called AFTER the user has manually run the Colab
fine_tuning.ipynb notebook on T4. The actual training does NOT happen here.
This node validates that the notebook produced its expected artifacts at known
Drive paths, then updates PipelineState with the verified paths.

CRITICAL: validate_fine_tune_artifacts() is the ground truth, not Crew.kickoff()
output. This guards against CrewAI bug #3154 where agents hallucinate tool
execution for operations that should take 20-30 minutes but complete in <1 second.

Exports:
    fine_tune_node(state: PipelineState) -> dict
"""

import os
from pathlib import Path

from crewai import Crew

from agents.fine_tune_agent import (
    create_fine_tune_agent,
    create_fine_tune_task,
    validate_fine_tune_artifacts,
)
from graph.state import PipelineState

# ---------------------------------------------------------------------------
# Drive artifact path constants
# ---------------------------------------------------------------------------
# Default Drive base path — override via DRIVE_BASE_PATH environment variable
# or set drive_path in PipelineState at graph.invoke() time.
_DEFAULT_DRIVE_BASE = "/content/drive/MyDrive/llm_clustering"

# LoRA checkpoint directory: saved by model.save_pretrained() in fine_tuning.ipynb
_CHECKPOINT_DIR_NAME = "mistral7b_lora_checkpoint"

# Sentinel file: written by notebook at training end (indicates clean completion)
_SENTINEL_FILE_NAME = "fine_tuning_complete.txt"

# Loss curve: written alongside sentinel by trainer.state.log_history dump
_LOSS_CURVE_FILE_NAME = "loss_curve.json"


def _get_artifact_paths(state: PipelineState) -> tuple[str, str]:
    """Resolve Drive artifact paths from state or environment.

    Priority:
        1. state["drive_path"] if present (set at graph.invoke() time)
        2. DRIVE_BASE_PATH environment variable
        3. _DEFAULT_DRIVE_BASE constant

    Args:
        state: Current PipelineState dict.

    Returns:
        Tuple of (checkpoint_dir, sentinel_path) as strings.
    """
    base = (
        state.get("drive_path")
        or os.environ.get("DRIVE_BASE_PATH")
        or _DEFAULT_DRIVE_BASE
    )
    checkpoint_dir = str(Path(base) / _CHECKPOINT_DIR_NAME)
    sentinel_path = str(Path(base) / _SENTINEL_FILE_NAME)
    return checkpoint_dir, sentinel_path


def fine_tune_node(state: PipelineState) -> dict:
    """LangGraph node that validates LoRA fine-tuning artifacts via FineTuneAgent.

    Wraps the CrewAI FineTuneAgent in a Crew, calls kickoff(), then
    INDEPENDENTLY validates artifacts via validate_fine_tune_artifacts().
    Never trusts crew output as confirmation — only Path.exists() checks count.

    Args:
        state: Current PipelineState dict. Reads:
            - drive_path (optional): base path for Drive artifact resolution.

    Returns:
        State update dict. On success:
            {
                "lora_checkpoint_path": str,   # Validated LoRA adapter directory
                "fine_tuning_complete": True,
                "loss_curve_path": str,         # Expected alongside sentinel
                "error": None,
            }
        On validation failure:
            {
                "error": str,  # Human-readable failure message with missing paths
            }
    """
    checkpoint_dir, sentinel_path = _get_artifact_paths(state)
    loss_curve_path = str(Path(sentinel_path).parent / _LOSS_CURVE_FILE_NAME)

    # Step 1: Run the CrewAI agent (orchestration narrative — not ground truth)
    agent = create_fine_tune_agent()
    task = create_fine_tune_task(
        agent=agent,
        checkpoint_dir=checkpoint_dir,
        sentinel_path=sentinel_path,
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=True)
    crew.kickoff()

    # Step 2: INDEPENDENTLY validate artifacts — never trust crew output
    # (Guards against CrewAI bug #3154: agents hallucinate tool execution)
    result = validate_fine_tune_artifacts(
        checkpoint_dir=checkpoint_dir,
        sentinel_path=sentinel_path,
    )

    if not result["valid"]:
        error_msg = (
            f"FineTuneAgent validation failed: {result['errors']}. "
            f"Ensure fine_tuning.ipynb completed successfully on Colab T4 "
            f"and artifacts were saved to Drive at: {checkpoint_dir}"
        )
        return {"error": error_msg}

    return {
        "lora_checkpoint_path": result["checkpoint_path"],
        "fine_tuning_complete": True,
        "loss_curve_path": loss_curve_path,
        "error": None,
    }
