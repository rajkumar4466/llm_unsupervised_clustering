"""
DataPrepAgent — CrewAI agent wrapped as a LangGraph node.

run_data_prep(state) is the LangGraph node function. It creates a CrewAI
Agent with all 5 data tools, runs the crew, parses the output, and validates
that expected artifact files were actually written to disk (prevents CrewAI
hallucination — Research Pitfall 4).
"""

import json
import os

from dotenv import load_dotenv

load_dotenv()

from crewai import Agent, Crew, Task

from graph.state import PipelineState
from tools.data_tools import (
    filter_and_clean,
    generate_contrastive_pairs,
    load_20newsgroups,
    push_dataset_to_hub,
    save_true_labels,
)


def run_data_prep(state: PipelineState) -> dict:
    """LangGraph node: orchestrate full data preparation pipeline via CrewAI DataPrepAgent.

    Creates a CrewAI Agent with all 5 @tool-decorated data functions, runs the
    crew to completion, parses the task output as JSON, and validates that all
    expected artifact files exist on disk.

    Args:
        state: PipelineState with drive_path, min_words, max_words, hf_repo_id set.

    Returns:
        dict of state updates: corpus_path, contrastive_pairs_path,
        true_labels_path, hf_dataset_pushed. Sets error if any artifact is missing.
    """
    drive_path = state["drive_path"]
    min_words = state["min_words"]
    max_words = state["max_words"]
    hf_repo_id = state["hf_repo_id"]

    agent = Agent(
        role="Data Engineer",
        goal=(
            "Load the 20 Newsgroups dataset with all metadata stripped, clean and filter "
            "the texts, generate contrastive training pairs by splitting each document at "
            "its midpoint, save the true labels separately for evaluation only, and push "
            "the contrastive pairs dataset to HuggingFace Hub for Colab access."
        ),
        backstory=(
            "Expert NLP data pipeline engineer. Meticulous about preventing metadata "
            "leakage — headers, footers, and quotes must never appear in model training "
            "data. Ensures true labels are isolated to evaluation-only files and never "
            "contaminate the contrastive training pairs."
        ),
        tools=[
            load_20newsgroups,
            filter_and_clean,
            generate_contrastive_pairs,
            save_true_labels,
            push_dataset_to_hub,
        ],
        verbose=True,
    )

    task = Task(
        description=(
            f"Complete the full data preparation pipeline in order:\n"
            f"1. Load 20 Newsgroups with ALL metadata stripped (headers, footers, quotes). "
            f"Save corpus.json to {drive_path}.\n"
            f"2. Filter documents with fewer than {min_words} words. "
            f"Truncate to {max_words} words. Save filtered_corpus.json to {drive_path}.\n"
            f"3. Generate contrastive pairs by splitting each filtered document at its "
            f"midpoint into (anchor, positive) halves. Discard pairs where either half "
            f"has fewer than 10 words. Save contrastive_pairs.json to {drive_path}.\n"
            f"4. Save true integer labels to a SEPARATE file (true_labels.npy) in "
            f"{drive_path}. These labels MUST NOT be used in training.\n"
            f"5. Push the contrastive pairs dataset to HuggingFace Hub at {hf_repo_id}.\n\n"
            f"Return a JSON dict with exactly these keys:\n"
            f"  corpus_path: absolute path to corpus.json\n"
            f"  contrastive_pairs_path: absolute path to contrastive_pairs.json\n"
            f"  true_labels_path: absolute path to true_labels.npy\n"
            f"  hf_dataset_pushed: true (boolean)"
        ),
        expected_output=(
            'JSON string with keys: corpus_path, contrastive_pairs_path, '
            'true_labels_path, hf_dataset_pushed. Example: '
            '{"corpus_path": "/data/corpus.json", '
            '"contrastive_pairs_path": "/data/contrastive_pairs.json", '
            '"true_labels_path": "/data/true_labels.npy", '
            '"hf_dataset_pushed": true}'
        ),
        agent=agent,
    )

    result = Crew(agents=[agent], tasks=[task]).kickoff()

    # Parse agent output — result.raw should be a JSON string
    try:
        updates = json.loads(result.raw)
    except Exception:
        # Fallback: agent may narrate instead of returning JSON — use known output paths
        updates = {
            "corpus_path": os.path.join(drive_path, "corpus.json"),
            "contrastive_pairs_path": os.path.join(drive_path, "contrastive_pairs.json"),
            "true_labels_path": os.path.join(drive_path, "true_labels.npy"),
            "hf_dataset_pushed": True,
        }

    # CRITICAL: Verify artifact files actually exist on disk (prevents CrewAI hallucination)
    # Research Pitfall 4: agent may report success without actually calling tools
    expected_artifacts = {
        "corpus_path": updates.get("corpus_path", os.path.join(drive_path, "corpus.json")),
        "contrastive_pairs_path": updates.get(
            "contrastive_pairs_path", os.path.join(drive_path, "contrastive_pairs.json")
        ),
        "true_labels_path": updates.get(
            "true_labels_path", os.path.join(drive_path, "true_labels.npy")
        ),
    }

    missing = [
        f"{key}: {path}"
        for key, path in expected_artifacts.items()
        if not os.path.exists(path)
    ]

    if missing:
        error_msg = (
            "DataPrepAgent completed but artifact files are missing (possible hallucination). "
            "Missing: " + "; ".join(missing)
        )
        updates["error"] = error_msg

    return updates
