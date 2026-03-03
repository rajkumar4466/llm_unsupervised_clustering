"""
Data preprocessing tools for the LLM Unsupervised Clustering pipeline.

Each public function is decorated with CrewAI's @tool so the DataPrepAgent
can call them via LLM-driven tool selection. The underlying logic lives in
_private plain functions so tests can call them directly without CrewAI overhead.

Anti-pattern avoided: true labels are never included in contrastive pairs output.
"""

import json
import os

import numpy as np
from crewai.tools import tool
from datasets import Dataset, DatasetDict
from sklearn.datasets import fetch_20newsgroups


# ---------------------------------------------------------------------------
# Private plain-Python implementations (tested directly)
# ---------------------------------------------------------------------------


def _load_20newsgroups(output_dir: str) -> str:
    """Load 20 Newsgroups with all metadata stripped and save as corpus.json.

    Strips headers, footers, and quotes so no From:/Subject:/> lines remain.
    Saves a list of {text: str, label: int} dicts.  Returns the file path.
    """
    data = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    corpus = [
        {"text": t, "label": int(l)}
        for t, l in zip(data.data, data.target)
    ]
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "corpus.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(corpus, f)
    return path


def _filter_and_clean(
    corpus_path: str,
    min_words: int,
    max_words: int,
    output_dir: str,
) -> str:
    """Normalize whitespace, filter short docs, truncate long docs.

    Reads corpus.json, drops documents with fewer than min_words words,
    truncates to max_words words, writes filtered_corpus.json.
    Returns the output file path.
    """
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    cleaned = []
    for doc in corpus:
        words = doc["text"].split()          # normalize whitespace implicitly
        if len(words) < min_words:
            continue
        words = words[:max_words]
        cleaned.append({"text": " ".join(words), "label": doc["label"]})

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "filtered_corpus.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f)
    return path


def _generate_contrastive_pairs(filtered_corpus_path: str, output_dir: str) -> str:
    """Generate (anchor, positive) pairs by splitting each document at its midpoint.

    Secondary filter: discards any pair where either half has < 10 words.
    Output contains ONLY 'anchor' and 'positive' keys — NO labels.
    Returns path to contrastive_pairs.json.
    """
    with open(filtered_corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    pairs = []
    for doc in corpus:
        words = doc["text"].split()
        mid = len(words) // 2
        anchor = " ".join(words[:mid])
        positive = " ".join(words[mid:])
        # Secondary filter: both halves must carry at least 10 words
        if len(anchor.split()) >= 10 and len(positive.split()) >= 10:
            pairs.append({"anchor": anchor, "positive": positive})

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "contrastive_pairs.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pairs, f)
    return path


def _save_true_labels(filtered_corpus_path: str, output_dir: str) -> str:
    """Save integer category labels to a separate .npy file for evaluation only.

    FOR EVALUATION ONLY — never import from training code.
    Reads filtered_corpus.json, extracts the 'label' field from each document,
    and persists as a numpy int array.  Returns path to true_labels.npy.
    """
    with open(filtered_corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    labels = np.array([doc["label"] for doc in corpus], dtype=np.int64)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "true_labels.npy")
    np.save(path, labels)
    return path


def _push_dataset_to_hub(contrastive_pairs_path: str, hf_repo_id: str) -> str:
    """Push contrastive pairs dataset to HuggingFace Hub.

    Reads contrastive_pairs.json, builds a HF Dataset with 'anchor' and 'positive'
    columns, wraps in DatasetDict({"train": ...}), pushes to Hub.
    Requires HF_TOKEN in environment or huggingface-cli login.
    Returns the repo_id on success.
    """
    with open(contrastive_pairs_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    ds = Dataset.from_dict({
        "anchor": [p["anchor"] for p in pairs],
        "positive": [p["positive"] for p in pairs],
    })
    dataset_dict = DatasetDict({"train": ds})
    dataset_dict.push_to_hub(hf_repo_id, token=os.environ.get("HF_TOKEN"))
    return hf_repo_id


# ---------------------------------------------------------------------------
# CrewAI @tool-decorated wrappers
# The DataPrepAgent's LLM reads these docstrings to decide which tool to call.
# ---------------------------------------------------------------------------


@tool("Load 20 Newsgroups")
def load_20newsgroups(output_dir: str) -> str:
    """Load the 20 Newsgroups dataset with all metadata stripped (headers, footers, quotes).

    Saves corpus.json — a list of {text, label} dicts — to output_dir.
    Returns the absolute path to corpus.json.
    Call this FIRST in the data preparation pipeline.
    """
    return _load_20newsgroups(output_dir)


@tool("Filter and Clean Texts")
def filter_and_clean(
    corpus_path: str,
    min_words: int,
    max_words: int,
    output_dir: str,
) -> str:
    """Normalize whitespace, remove documents shorter than min_words, truncate to max_words.

    Reads corpus.json at corpus_path, applies filtering and truncation,
    writes filtered_corpus.json to output_dir.
    Returns the absolute path to filtered_corpus.json.
    Call this AFTER load_20newsgroups.
    """
    return _filter_and_clean(corpus_path, min_words, max_words, output_dir)


@tool("Generate Contrastive Pairs")
def generate_contrastive_pairs(filtered_corpus_path: str, output_dir: str) -> str:
    """Split each filtered document at its midpoint into (anchor, positive) halves.

    Applies a secondary filter: discards pairs where either half has fewer than 10 words.
    Output contains ONLY 'anchor' and 'positive' keys — no labels ever included.
    Writes contrastive_pairs.json to output_dir.
    Returns the absolute path to contrastive_pairs.json.
    Call this AFTER filter_and_clean.
    """
    return _generate_contrastive_pairs(filtered_corpus_path, output_dir)


@tool("Save True Labels")
def save_true_labels(filtered_corpus_path: str, output_dir: str) -> str:
    """Save category labels to a separate .npy file FOR EVALUATION ONLY — never for training.

    Reads filtered_corpus.json at filtered_corpus_path, extracts integer labels,
    saves as true_labels.npy in output_dir.
    Returns the absolute path to true_labels.npy.
    WARNING: This file must NEVER be imported by fine-tuning or embedding code.
    """
    return _save_true_labels(filtered_corpus_path, output_dir)


@tool("Push Dataset to HuggingFace Hub")
def push_dataset_to_hub(contrastive_pairs_path: str, hf_repo_id: str) -> str:
    """Push the contrastive pairs dataset to HuggingFace Hub for Colab access.

    Reads contrastive_pairs.json at contrastive_pairs_path, creates a HuggingFace
    Dataset with 'anchor' and 'positive' columns, wraps in DatasetDict({"train": ...}),
    and pushes to hf_repo_id on HuggingFace Hub.
    Requires HF_TOKEN environment variable or prior huggingface-cli login.
    Returns the repo_id on success.
    Call this LAST after save_true_labels.
    """
    return _push_dataset_to_hub(contrastive_pairs_path, hf_repo_id)
