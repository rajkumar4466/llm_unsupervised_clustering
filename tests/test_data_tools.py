"""
Unit tests for tools/data_tools.py

Tests call the private plain-function cores (_load_20newsgroups, etc.) directly
to avoid CrewAI tool invocation overhead in the test suite.

slow tests: marked with @pytest.mark.slow — download ~14MB of 20 Newsgroups data.
Run fast tests only: pytest tests/test_data_tools.py -k "not slow"
Run slow tests:      pytest tests/test_data_tools.py -m slow
"""

import json
import os

import numpy as np
import pytest

from tools.data_tools import (
    _filter_and_clean,
    _generate_contrastive_pairs,
    _load_20newsgroups,
    _save_true_labels,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_corpus(path: str, docs: list) -> None:
    """Write a list of {text, label} dicts to path as JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(docs, f)


# ---------------------------------------------------------------------------
# Task 1: load_20newsgroups (slow — downloads ~14MB)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_load_20newsgroups(tmp_path):
    """Verify corpus.json is written correctly and contains no metadata leakage."""
    output_dir = str(tmp_path / "corpus")
    returned_path = _load_20newsgroups(output_dir)

    # File exists at returned path
    assert os.path.exists(returned_path), "corpus.json was not created"
    assert returned_path.endswith("corpus.json")

    # Valid JSON
    with open(returned_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Corpus size
    assert len(corpus) > 10000, f"Expected > 10000 docs, got {len(corpus)}"

    # Schema
    for entry in corpus[:100]:   # spot-check first 100
        assert "text" in entry, "Missing 'text' key"
        assert "label" in entry, "Missing 'label' key"
        assert isinstance(entry["text"], str)
        assert isinstance(entry["label"], int)

    # Metadata leak check — no header lines in any document
    metadata_markers = ["From:", "Subject:", "Newsgroups:", "Organization:", "Lines:"]
    for marker in metadata_markers:
        leaking = [e for e in corpus[:500] if marker in e["text"]]
        assert len(leaking) == 0, (
            f"Metadata marker '{marker}' found in {len(leaking)} docs — "
            "headers/footers/quotes not stripped!"
        )


# ---------------------------------------------------------------------------
# Task 2: filter_and_clean
# ---------------------------------------------------------------------------


def test_filter_and_clean_removes_short_docs(tmp_path):
    """Docs with fewer than min_words words must be removed."""
    corpus_path = str(tmp_path / "corpus.json")
    output_dir = str(tmp_path / "filtered")

    # 3-word doc (should be removed with min_words=20)
    short_doc = "too short text"
    # 30-word doc (should survive)
    long_doc = " ".join(f"word{i}" for i in range(30))

    _write_corpus(corpus_path, [
        {"text": short_doc, "label": 0},
        {"text": long_doc, "label": 1},
    ])

    result_path = _filter_and_clean(corpus_path, min_words=20, max_words=256, output_dir=output_dir)

    with open(result_path, "r", encoding="utf-8") as f:
        filtered = json.load(f)

    assert len(filtered) == 1, f"Expected 1 doc after filtering short docs, got {len(filtered)}"
    assert filtered[0]["label"] == 1


def test_filter_and_clean_truncates_long_docs(tmp_path):
    """Docs longer than max_words must be truncated to exactly max_words words."""
    corpus_path = str(tmp_path / "corpus.json")
    output_dir = str(tmp_path / "filtered")

    # 300-word doc — exceeds max_words=256
    very_long_doc = " ".join(f"word{i}" for i in range(300))

    _write_corpus(corpus_path, [
        {"text": very_long_doc, "label": 2},
    ])

    result_path = _filter_and_clean(corpus_path, min_words=20, max_words=256, output_dir=output_dir)

    with open(result_path, "r", encoding="utf-8") as f:
        filtered = json.load(f)

    assert len(filtered) == 1
    word_count = len(filtered[0]["text"].split())
    assert word_count == 256, f"Expected 256 words after truncation, got {word_count}"


def test_filter_and_clean_normalizes_whitespace(tmp_path):
    """Whitespace normalization: extra spaces/tabs/newlines collapsed to single space."""
    corpus_path = str(tmp_path / "corpus.json")
    output_dir = str(tmp_path / "filtered")

    # 25-word doc with messy whitespace
    messy = "  word1   word2\tword3\nword4  " + " ".join(f"w{i}" for i in range(21))

    _write_corpus(corpus_path, [
        {"text": messy, "label": 0},
    ])

    result_path = _filter_and_clean(corpus_path, min_words=20, max_words=256, output_dir=output_dir)

    with open(result_path, "r", encoding="utf-8") as f:
        filtered = json.load(f)

    assert len(filtered) == 1
    # No double spaces, no leading/trailing whitespace
    text = filtered[0]["text"]
    assert "  " not in text, "Double space found after normalization"
    assert text == text.strip(), "Leading/trailing whitespace not stripped"


def test_filter_and_clean_output_schema(tmp_path):
    """Output entries must have 'text' and 'label' keys — same schema as corpus.json."""
    corpus_path = str(tmp_path / "corpus.json")
    output_dir = str(tmp_path / "filtered")

    docs = [{"text": " ".join(f"word{i}" for i in range(30)), "label": j} for j in range(5)]
    _write_corpus(corpus_path, docs)

    result_path = _filter_and_clean(corpus_path, min_words=20, max_words=256, output_dir=output_dir)

    with open(result_path, "r", encoding="utf-8") as f:
        filtered = json.load(f)

    for entry in filtered:
        assert set(entry.keys()) == {"text", "label"}, f"Unexpected keys: {entry.keys()}"


# ---------------------------------------------------------------------------
# Task 3: generate_contrastive_pairs
# ---------------------------------------------------------------------------


def test_generate_contrastive_pairs_schema(tmp_path):
    """Output pairs must have ONLY 'anchor' and 'positive' keys — no 'label'."""
    corpus_path = str(tmp_path / "filtered_corpus.json")
    output_dir = str(tmp_path / "pairs")

    # 40-word docs — midpoint at 20 words each half, well above 10-word minimum
    docs = [
        {"text": " ".join(f"word{i}" for i in range(40)), "label": j}
        for j in range(5)
    ]
    _write_corpus(corpus_path, docs)

    result_path = _generate_contrastive_pairs(corpus_path, output_dir)

    with open(result_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    assert len(pairs) == 5
    for pair in pairs:
        assert set(pair.keys()) == {"anchor", "positive"}, (
            f"Pair has unexpected keys: {pair.keys()} — label must NOT be present"
        )


def test_generate_contrastive_pairs_each_half_min_words(tmp_path):
    """Each half of every pair must have at least 10 words."""
    corpus_path = str(tmp_path / "filtered_corpus.json")
    output_dir = str(tmp_path / "pairs")

    docs = [
        {"text": " ".join(f"word{i}" for i in range(40)), "label": 0},
    ]
    _write_corpus(corpus_path, docs)

    result_path = _generate_contrastive_pairs(corpus_path, output_dir)

    with open(result_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    for pair in pairs:
        anchor_len = len(pair["anchor"].split())
        positive_len = len(pair["positive"].split())
        assert anchor_len >= 10, f"Anchor has only {anchor_len} words"
        assert positive_len >= 10, f"Positive has only {positive_len} words"


def test_generate_contrastive_pairs_filters_short_halves(tmp_path):
    """Pairs where either half would be < 10 words must be discarded."""
    corpus_path = str(tmp_path / "filtered_corpus.json")
    output_dir = str(tmp_path / "pairs")

    # 16-word doc: midpoint at 8 words — both halves < 10 → must be discarded
    short_doc = " ".join(f"w{i}" for i in range(16))
    # 40-word doc: midpoint at 20 words — both halves >= 10 → must be kept
    long_doc = " ".join(f"word{i}" for i in range(40))

    _write_corpus(corpus_path, [
        {"text": short_doc, "label": 0},
        {"text": long_doc, "label": 1},
    ])

    result_path = _generate_contrastive_pairs(corpus_path, output_dir)

    with open(result_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    assert len(pairs) == 1, (
        f"Expected 1 pair (16-word doc discarded), got {len(pairs)}"
    )


def test_generate_contrastive_pairs_no_empty_strings(tmp_path):
    """No pair should contain empty anchor or positive strings."""
    corpus_path = str(tmp_path / "filtered_corpus.json")
    output_dir = str(tmp_path / "pairs")

    docs = [{"text": " ".join(f"word{i}" for i in range(40)), "label": j} for j in range(10)]
    _write_corpus(corpus_path, docs)

    result_path = _generate_contrastive_pairs(corpus_path, output_dir)

    with open(result_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    for pair in pairs:
        assert pair["anchor"].strip() != "", "Empty anchor found"
        assert pair["positive"].strip() != "", "Empty positive found"


# ---------------------------------------------------------------------------
# Task 4: save_true_labels
# ---------------------------------------------------------------------------


def test_save_true_labels_file_created(tmp_path):
    """true_labels.npy must be created at the returned path."""
    corpus_path = str(tmp_path / "filtered_corpus.json")
    output_dir = str(tmp_path / "labels")

    docs = [{"text": "some text here", "label": i % 5} for i in range(20)]
    _write_corpus(corpus_path, docs)

    result_path = _save_true_labels(corpus_path, output_dir)

    assert os.path.exists(result_path), "true_labels.npy was not created"
    assert result_path.endswith("true_labels.npy")


def test_save_true_labels_values_match(tmp_path):
    """Saved labels array must match the 'label' values in filtered_corpus.json."""
    corpus_path = str(tmp_path / "filtered_corpus.json")
    output_dir = str(tmp_path / "labels")

    expected_labels = [3, 7, 1, 15, 0]
    docs = [{"text": f"text {i}", "label": lbl} for i, lbl in enumerate(expected_labels)]
    _write_corpus(corpus_path, docs)

    result_path = _save_true_labels(corpus_path, output_dir)

    loaded = np.load(result_path)
    np.testing.assert_array_equal(
        loaded,
        np.array(expected_labels, dtype=np.int64),
        err_msg="Saved labels do not match input labels",
    )


def test_save_true_labels_is_numpy_int_array(tmp_path):
    """Saved array must be a numpy integer array."""
    corpus_path = str(tmp_path / "filtered_corpus.json")
    output_dir = str(tmp_path / "labels")

    docs = [{"text": "sample text", "label": i} for i in range(10)]
    _write_corpus(corpus_path, docs)

    result_path = _save_true_labels(corpus_path, output_dir)

    loaded = np.load(result_path)
    assert loaded.dtype in (np.int32, np.int64), (
        f"Expected integer dtype, got {loaded.dtype}"
    )
    assert loaded.ndim == 1, f"Expected 1D array, got shape {loaded.shape}"
    assert len(loaded) == 10
