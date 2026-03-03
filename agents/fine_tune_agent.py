"""
FineTuneAgent — CrewAI agent definition for LoRA checkpoint artifact validation.

Architecture: Agents in Phase 2 are thin artifact-validation shells. The actual
fine-tuning runs in a Colab T4 notebook. This agent validates that the notebook
produced its expected outputs (LoRA checkpoint, sentinel file, loss_curve.json)
at known Drive paths before the LangGraph node marks the step complete.

CRITICAL: validate_fine_tune_artifacts() is the ground truth. LangGraph nodes
MUST call it independently of Crew.kickoff() output — never trust agent text
output alone (CrewAI bug #3154: agents hallucinate tool execution in <1 second
for operations that should take 20-30 minutes).

Exports:
    create_fine_tune_agent() -> crewai.Agent
    create_fine_tune_task(agent, checkpoint_dir, sentinel_path) -> crewai.Task
    validate_fine_tune_artifacts(checkpoint_dir, sentinel_path) -> dict
"""

from pathlib import Path
from typing import Optional

from crewai import Agent, Task

from graph.state import PipelineState


def create_fine_tune_agent() -> Agent:
    """Create and return the CrewAI FineTuneAgent.

    The agent validates that LoRA adapter weights are saved to Drive after
    Colab training completes. It is an artifact-validation coordinator, not
    an LLM reasoning loop — it has no tools and delegates ground-truth
    verification to validate_fine_tune_artifacts().

    Returns:
        crewai.Agent configured as Fine-Tuning Coordinator.
    """
    return Agent(
        role="Fine-Tuning Coordinator",
        goal=(
            "Validate that LoRA adapter weights are saved to Drive after Colab "
            "training completes. Confirm that adapter_config.json, the sentinel "
            "file, and loss_curve.json all exist at their expected Drive paths."
        ),
        backstory=(
            "Monitors Colab notebook execution and verifies that fine-tuning "
            "artifacts are correctly written to Google Drive before downstream "
            "embedding extraction begins. Expert at distinguishing genuine "
            "training completion (artifacts on disk, sentinel written) from "
            "premature success reports. Knows that a training run completing "
            "in under 5 minutes on a 3K-sample dataset means something went wrong."
        ),
        tools=[],  # No LLM tools — pure artifact validation via validate_fine_tune_artifacts()
        max_iter=3,
        verbose=True,
    )


def create_fine_tune_task(
    agent: Agent,
    checkpoint_dir: str,
    sentinel_path: str,
) -> Task:
    """Create a CrewAI Task for LoRA checkpoint validation.

    The task description instructs the agent to check for sentinel file
    existence, checkpoint directory contents, and loss curve file. The
    LangGraph node MUST independently call validate_fine_tune_artifacts()
    — never rely on this task's output string as ground truth.

    Args:
        agent: The FineTuneAgent from create_fine_tune_agent().
        checkpoint_dir: Drive path to the LoRA adapter directory.
                        Should contain adapter_config.json after training.
        sentinel_path: Drive path to the training completion sentinel file.
                       Written by the Colab notebook at the end of training.

    Returns:
        crewai.Task for fine-tuning artifact validation.
    """
    loss_curve_path = str(Path(sentinel_path).parent / "loss_curve.json")

    return Task(
        description=(
            f"Verify that the Colab fine-tuning notebook has completed successfully "
            f"by checking the following artifacts at their expected Drive paths:\n\n"
            f"1. Sentinel file exists: {sentinel_path}\n"
            f"   (Written by notebook at end of training — absence means training "
            f"did not complete or crashed)\n\n"
            f"2. LoRA checkpoint directory exists and contains adapter_config.json:\n"
            f"   {checkpoint_dir}/adapter_config.json\n"
            f"   (adapter_model.safetensors should also be present)\n\n"
            f"3. Training loss curve exists: {loss_curve_path}\n"
            f"   (JSON list of training log history from trainer.state.log_history)\n\n"
            f"Report the verified checkpoint path if all checks pass. "
            f"List specific missing files if any check fails."
        ),
        expected_output=(
            f"Path to verified LoRA checkpoint directory: {checkpoint_dir}. "
            f"Confirmation that sentinel and loss_curve.json are present."
        ),
        agent=agent,
    )


def validate_fine_tune_artifacts(
    checkpoint_dir: str,
    sentinel_path: str,
) -> dict:
    """Validate that LoRA fine-tuning artifacts exist at expected paths.

    Pure Python validation function — no CrewAI dependency. This is the
    ground truth that LangGraph nodes must call independently of agent output.
    Checks Path.exists() for all required fine-tuning artifacts.

    Args:
        checkpoint_dir: Drive path to the LoRA adapter directory.
        sentinel_path: Drive path to the training completion sentinel file.

    Returns:
        dict with keys:
            valid (bool): True only if ALL required artifacts exist.
            checkpoint_path (str): The validated checkpoint_dir path.
            errors (list[str]): List of error messages for missing artifacts.
                                Empty list when valid=True.

    Example (nonexistent paths):
        >>> result = validate_fine_tune_artifacts('/nonexistent', '/nonexistent')
        >>> result['valid']
        False
        >>> len(result['errors']) > 0
        True
    """
    errors = []
    checkpoint_path = Path(checkpoint_dir)
    sentinel = Path(sentinel_path)

    # Check 1: Sentinel file (indicates training completed without crash)
    if not sentinel.exists():
        errors.append(
            f"Sentinel file not found: {sentinel_path} "
            f"(training may not have completed or Colab runtime disconnected)"
        )

    # Check 2: LoRA checkpoint directory
    if not checkpoint_path.exists():
        errors.append(
            f"LoRA checkpoint directory not found: {checkpoint_dir}"
        )
    else:
        # Check 2a: adapter_config.json (required PEFT artifact)
        adapter_config = checkpoint_path / "adapter_config.json"
        if not adapter_config.exists():
            errors.append(
                f"adapter_config.json not found in checkpoint directory: {checkpoint_dir} "
                f"(model.save_pretrained() may have failed or saved to wrong location)"
            )

    # Check 3: loss_curve.json (training log history)
    loss_curve = sentinel.parent / "loss_curve.json"
    if not loss_curve.exists():
        errors.append(
            f"loss_curve.json not found: {loss_curve} "
            f"(expected alongside sentinel file in same directory)"
        )

    return {
        "valid": len(errors) == 0,
        "checkpoint_path": checkpoint_dir,
        "errors": errors,
    }
