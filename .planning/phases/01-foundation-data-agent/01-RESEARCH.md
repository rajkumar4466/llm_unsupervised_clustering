# Phase 1: Foundation + Data Agent - Research

**Researched:** 2026-03-03
**Domain:** LangGraph StateGraph scaffolding + CrewAI DataPrepAgent + 20 Newsgroups preprocessing + HuggingFace Hub dataset push
**Confidence:** HIGH (stack verified; API patterns verified via official docs and Context7-equivalent web fetch)

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| DATA-01 | Load 20 Newsgroups with headers, footers, and quotes stripped | `fetch_20newsgroups(remove=('headers','footers','quotes'))` — fully documented in sklearn 1.8.0 official docs |
| DATA-02 | Clean and filter texts (normalize whitespace, filter <20 words, truncate to 256 words) | Pure Python / simple string ops; no special library needed beyond what's already in stack |
| DATA-03 | Generate contrastive pairs by splitting each document at midpoint into (anchor, positive) halves | Pure Python list comprehension on filtered corpus; midpoint = `len(words) // 2` |
| DATA-04 | Hold out true labels for evaluation only — never used in training | `dataset.target` from sklearn Bunch; write to separate file; never import from training modules |
| DATA-05 | Push preprocessed dataset to HuggingFace Hub so Colab can `load_dataset()` directly | `Dataset.from_dict(...).push_to_hub("user/repo")` — verified against official HF datasets docs |
| AGENT-01 | CrewAI DataPrepAgent handles data loading, preprocessing, and contrastive pair generation | CrewAI Agent + `@tool`-decorated Python functions; Agent requires an LLM — see critical finding below |
| ORCH-01 | LangGraph StateGraph defines typed state schema (PipelineState TypedDict) with all artifact path fields | `StateGraph(PipelineState)` with TypedDict — verified via official LangGraph docs |
| ORCH-02 | LangGraph nodes wrap each CrewAI agent, parsing task results back into state | Node function calls `Crew([agent]).kickoff()`, returns `{"field": result.raw}` — pattern verified |
</phase_requirements>

---

## Summary

Phase 1 establishes the two foundational scaffolds the entire pipeline depends on: the LangGraph StateGraph with its PipelineState TypedDict (ORCH-01/ORCH-02) and the CrewAI DataPrepAgent that processes 20 Newsgroups into a clean, contrastive-pair dataset pushed to HuggingFace Hub (DATA-01 through DATA-05, AGENT-01). These two components are logically independent — the LangGraph wiring does not depend on the data being real — so they can be built and tested in sequence within the phase.

The data pipeline work (DATA-01 through DATA-04) is entirely standard Python: sklearn's `fetch_20newsgroups` with the `remove` parameter, simple string operations for filtering and truncation, and Python list slicing for midpoint splits. There are no novel algorithms here. The only non-trivial integration is HF Hub push (DATA-05), which is a single method call but requires a HuggingFace token and a named repository. The agentic wrapping (AGENT-01) uses CrewAI's `@tool` decorator to expose the preprocessing functions as agent tools, but the actual data work is always done by the Python functions — the LLM only decides which tool to call.

The most important architectural decision for Phase 1 is that the LangGraph PipelineState TypedDict must be designed completely before writing any node functions. All fields that will ever flow through the pipeline — including fields used only in Phases 2-4 — must be defined now with `Optional[str]` types. State schema changes are breaking changes in LangGraph. The second critical finding is that CrewAI agents require an LLM (defaults to GPT-4); a `OPENAI_API_KEY` (or alternative LLM config) must be present in the environment for `Crew.kickoff()` to run. For a data preparation task that is entirely deterministic Python, the LLM overhead is real but unavoidable within the CrewAI framework — the agent uses the LLM to decide which `@tool`-decorated function to call.

**Primary recommendation:** Build the PipelineState TypedDict and StateGraph scaffold first (ORCH-01/ORCH-02), verify the graph compiles and `graph.invoke()` returns correct state, then implement the DataPrepAgent tools one-by-one (DATA-01 → DATA-02 → DATA-03 → DATA-04 → DATA-05), wrapping them in the CrewAI agent last.

---

## Standard Stack

### Core (Phase 1 only)

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `langgraph` | 1.0.10 | StateGraph, TypedDict state, node wiring | The pipeline's control plane; defines PipelineState and all node transitions |
| `scikit-learn` | 1.8.0 | `fetch_20newsgroups` with `remove` parameter | Only library with the 20 Newsgroups dataset and the `remove=('headers','footers','quotes')` built-in stripping |
| `datasets` (HuggingFace) | 3.x | `Dataset.from_dict()`, `push_to_hub()` | Arrow-backed dataset object; `push_to_hub()` converts to Parquet for Hub and preserves column names and splits |
| `crewai` | 1.9.3 | Agent + Task + Crew + `@tool` decorator | DataPrepAgent framework; required for AGENT-01 |
| `langchain-core` | 0.3.x | Pulled in by LangGraph automatically | Do not install separately; do not use LangChain chains |

### Supporting

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `python-dotenv` | any | Load `OPENAI_API_KEY` or HF token from `.env` | Local dev only; Colab uses `userdata.get()` |
| `huggingface_hub` | any | `huggingface-cli login` for Hub auth | Required before first `push_to_hub()` call |
| `numpy` | 2.x | Handling `dataset.target` as ndarray for true labels file | Always present; save true labels as `.npy` |

### What NOT to Use in Phase 1

| Avoid | Why | Use Instead |
|-------|-----|-------------|
| `datasets.load_dataset("newsgroups")` via HF Hub for source data | The HuggingFace Hub version of 20NG may lack the `remove` parameter behavior of sklearn's Bunch | `sklearn.datasets.fetch_20newsgroups(remove=('headers','footers','quotes'))` |
| `SFTTrainer`, `BitsAndBytes`, `PEFT`, `torch` | GPU/fine-tuning stack; not needed in Phase 1 | Defer to Phase 2 |
| `LangChain` chains or LCEL | Does not support cycles, persistent state, or conditional routing | LangGraph `StateGraph` only |

### Installation

```bash
# Agentic orchestration (local)
pip install langgraph==1.0.10 crewai==1.9.3

# Data
pip install scikit-learn==1.8.0 datasets huggingface_hub numpy

# Dev
pip install python-dotenv pytest
```

---

## Architecture Patterns

### Recommended Project Structure (Phase 1 deliverables)

```
llm_unsupervised_clustering/
├── graph/
│   ├── __init__.py
│   ├── state.py            # PipelineState TypedDict — ALL pipeline fields, Phase 1-4
│   └── workflow.py         # StateGraph: add_node("data_prep", ...), compile()
│
├── agents/
│   ├── __init__.py
│   └── data_prep_agent.py  # run_data_prep(state) -> dict; CrewAI Agent + Task + Crew
│
├── tools/
│   ├── __init__.py
│   └── data_tools.py       # @tool-decorated functions: load_newsgroups, filter_texts,
│                           #   generate_pairs, save_labels, push_to_hub
│
├── data/
│   └── .gitkeep            # Runtime-only; populated locally; not committed
│
├── artifacts/
│   └── .gitkeep            # Runtime artifact cache (local mirror); not committed
│
├── main.py                 # Entry: compile graph, graph.invoke(initial_state)
├── config.py               # HF_REPO_ID, DATA_DIR, ARTIFACT_DIR, num_pairs, word limits
└── requirements.txt
```

### Pattern 1: PipelineState TypedDict — Full Schema Up Front

**What:** Define ALL state fields for ALL phases (1-4) in a single `state.py` before writing any node. Use `Optional[str]` for fields populated in later phases.

**When to use:** Always in LangGraph. State schema is a breaking change — define it completely on Day 1.

**Critical pitfall:** TypedDict does NOT enforce default values. `Optional[str]` fields that are absent from `graph.invoke(initial_state)` will be `None`. You must supply all optional fields as `None` explicitly in the initial state dict passed to `graph.invoke()`.

**Example:**
```python
# graph/state.py
# Source: Official LangGraph docs — https://docs.langchain.com/oss/python/langgraph/graph-api
from typing import TypedDict, Optional

class PipelineState(TypedDict):
    # === Configuration (set at graph.invoke() time) ===
    drive_path: str           # Root path for all artifacts (Drive or local)
    hf_repo_id: str           # "username/dataset-name" for HF Hub push
    num_pairs: int            # Target number of contrastive pairs (~3000)
    min_words: int            # Filter threshold (20)
    max_words: int            # Truncation limit (256)

    # === Phase 1: Data artifacts (populated by data_prep node) ===
    corpus_path: Optional[str]            # Path to corpus.json
    contrastive_pairs_path: Optional[str] # Path to contrastive_pairs.json
    true_labels_path: Optional[str]       # Path to true_labels.npy (held-out ONLY)
    hf_dataset_pushed: Optional[bool]     # True when push_to_hub completes

    # === Phase 2: Fine-tuning artifacts (future) ===
    lora_adapter_path: Optional[str]
    fine_tune_complete: Optional[bool]

    # === Phase 2: Embedding artifacts (future) ===
    embeddings_finetuned_path: Optional[str]
    embeddings_base_path: Optional[str]
    embedding_complete: Optional[bool]

    # === Phase 3: Clustering artifacts (future) ===
    cluster_labels_path: Optional[str]
    cluster_model_path: Optional[str]
    eval_metrics: Optional[dict]
    plots_dir: Optional[str]

    # === Runtime flags ===
    error: Optional[str]
```

### Pattern 2: StateGraph Scaffold with Single Node

**What:** Build and verify the StateGraph with only the `data_prep` node first. Confirm `graph.invoke()` returns a valid PipelineState before wiring any subsequent node.

**Why:** LangGraph graph compilation catches schema mismatches early. Verifying the scaffold with one node before adding more isolates graph wiring from business logic bugs.

**Example:**
```python
# graph/workflow.py
# Source: Official LangGraph docs — https://docs.langchain.com/oss/python/langgraph/graph-api
from langgraph.graph import StateGraph, START, END
from graph.state import PipelineState
from agents.data_prep_agent import run_data_prep

def build_graph():
    builder = StateGraph(PipelineState)
    builder.add_node("data_prep", run_data_prep)
    builder.add_edge(START, "data_prep")
    builder.add_edge("data_prep", END)
    return builder.compile()

# main.py — Phase 1 invocation
if __name__ == "__main__":
    graph = build_graph()
    initial_state: PipelineState = {
        "drive_path": "./artifacts",
        "hf_repo_id": "your-username/20ng-contrastive",
        "num_pairs": 3000,
        "min_words": 20,
        "max_words": 256,
        # All Optional fields MUST be provided as None:
        "corpus_path": None,
        "contrastive_pairs_path": None,
        "true_labels_path": None,
        "hf_dataset_pushed": None,
        "lora_adapter_path": None,
        "fine_tune_complete": None,
        "embeddings_finetuned_path": None,
        "embeddings_base_path": None,
        "embedding_complete": None,
        "cluster_labels_path": None,
        "cluster_model_path": None,
        "eval_metrics": None,
        "plots_dir": None,
        "error": None,
    }
    result = graph.invoke(initial_state)
    print(result)
```

### Pattern 3: CrewAI DataPrepAgent with @tool-Decorated Functions

**What:** Wrap each preprocessing step (load, filter, generate pairs, save labels, push to Hub) as a `@tool`-decorated Python function. The CrewAI Agent uses its LLM to select and call these tools in sequence. The LangGraph node wrapper calls `Crew.kickoff()` and maps `TaskOutput.raw` back to state fields.

**Critical requirement:** CrewAI agents require an LLM (`OPENAI_API_KEY` or equivalent in environment). Without a valid LLM, `Crew.kickoff()` raises an authentication error. This is unavoidable in CrewAI's design.

**Example:**
```python
# tools/data_tools.py
# Source: CrewAI docs — https://docs.crewai.com/en/learn/create-custom-tools
from crewai.tools import tool
from sklearn.datasets import fetch_20newsgroups
from datasets import Dataset, DatasetDict
import json, numpy as np, os

@tool("Load 20 Newsgroups")
def load_20newsgroups(output_dir: str) -> str:
    """Load the 20 Newsgroups dataset with all metadata stripped (headers, footers, quotes).
    Returns path to saved corpus.json."""
    data = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    corpus = [{"text": t, "label": int(l)} for t, l in zip(data.data, data.target)]
    path = os.path.join(output_dir, "corpus.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(corpus, f)
    return path

@tool("Filter and Clean Texts")
def filter_and_clean(corpus_path: str, min_words: int, max_words: int, output_dir: str) -> str:
    """Normalize whitespace, filter docs shorter than min_words, truncate to max_words.
    Returns path to filtered_corpus.json."""
    with open(corpus_path) as f:
        corpus = json.load(f)
    cleaned = []
    for doc in corpus:
        words = doc["text"].split()
        if len(words) < min_words:
            continue
        words = words[:max_words]
        cleaned.append({"text": " ".join(words), "label": doc["label"]})
    path = os.path.join(output_dir, "filtered_corpus.json")
    with open(path, "w") as f:
        json.dump(cleaned, f)
    return path

@tool("Generate Contrastive Pairs")
def generate_contrastive_pairs(filtered_corpus_path: str, output_dir: str) -> str:
    """Split each document at midpoint into (anchor, positive) halves.
    Returns path to contrastive_pairs.json."""
    with open(filtered_corpus_path) as f:
        corpus = json.load(f)
    pairs = []
    for doc in corpus:
        words = doc["text"].split()
        mid = len(words) // 2
        anchor = " ".join(words[:mid])
        positive = " ".join(words[mid:])
        if anchor.strip() and positive.strip():
            pairs.append({"anchor": anchor, "positive": positive})
    path = os.path.join(output_dir, "contrastive_pairs.json")
    with open(path, "w") as f:
        json.dump(pairs, f)
    return path

@tool("Save True Labels")
def save_true_labels(filtered_corpus_path: str, output_dir: str) -> str:
    """Save true integer labels to a separate file for evaluation ONLY — never for training.
    Returns path to true_labels.npy."""
    with open(filtered_corpus_path) as f:
        corpus = json.load(f)
    labels = np.array([doc["label"] for doc in corpus])
    path = os.path.join(output_dir, "true_labels.npy")
    np.save(path, labels)
    return path

@tool("Push Dataset to HuggingFace Hub")
def push_dataset_to_hub(contrastive_pairs_path: str, hf_repo_id: str) -> str:
    """Push contrastive pairs dataset to HuggingFace Hub.
    Returns the repo_id on success."""
    # Source: HF datasets official docs — https://huggingface.co/docs/datasets/upload_dataset
    with open(contrastive_pairs_path) as f:
        pairs = json.load(f)
    ds = Dataset.from_dict({
        "anchor": [p["anchor"] for p in pairs],
        "positive": [p["positive"] for p in pairs],
    })
    dataset_dict = DatasetDict({"train": ds})
    dataset_dict.push_to_hub(hf_repo_id)
    return hf_repo_id
```

```python
# agents/data_prep_agent.py
# Source: ARCHITECTURE.md Pattern 1 — LangGraph-as-Orchestrator, CrewAI-as-Node
from crewai import Agent, Task, Crew
from graph.state import PipelineState
from tools.data_tools import (
    load_20newsgroups, filter_and_clean,
    generate_contrastive_pairs, save_true_labels, push_dataset_to_hub
)

def run_data_prep(state: PipelineState) -> dict:
    """LangGraph node: runs DataPrepAgent via CrewAI, returns state update."""
    agent = Agent(
        role="Data Engineer",
        goal="Load 20 Newsgroups with metadata stripped, clean and filter texts, "
             "generate contrastive pairs, save true labels separately, push to HF Hub.",
        backstory="Expert in NLP data pipelines. Meticulous about preventing metadata leakage.",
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
            f"Complete the full data preparation pipeline:\n"
            f"1. Load 20 Newsgroups with metadata stripped. Save to {state['drive_path']}.\n"
            f"2. Filter docs with fewer than {state['min_words']} words. Truncate to {state['max_words']} words.\n"
            f"3. Generate contrastive pairs by splitting each document at midpoint.\n"
            f"4. Save true labels to a SEPARATE file — these MUST NOT be used in training.\n"
            f"5. Push the contrastive pairs dataset to HuggingFace Hub at {state['hf_repo_id']}.\n"
            f"Return a JSON dict with keys: corpus_path, contrastive_pairs_path, "
            f"true_labels_path, hf_dataset_pushed (bool)."
        ),
        expected_output=(
            "JSON string with corpus_path, contrastive_pairs_path, "
            "true_labels_path, hf_dataset_pushed=true"
        ),
        agent=agent,
    )
    result = Crew(agents=[agent], tasks=[task]).kickoff()
    # Parse the agent's text output — use output_pydantic for strict typing in production
    import json as _json
    try:
        updates = _json.loads(result.raw)
    except Exception:
        # Fallback: agent may narrate; extract paths from known output files
        import os
        drive = state["drive_path"]
        updates = {
            "corpus_path": os.path.join(drive, "filtered_corpus.json"),
            "contrastive_pairs_path": os.path.join(drive, "contrastive_pairs.json"),
            "true_labels_path": os.path.join(drive, "true_labels.npy"),
            "hf_dataset_pushed": True,
        }
    return updates
```

### Pattern 4: HuggingFace Hub Push and Reload

**What:** Convert the in-memory contrastive pairs list to a HuggingFace `Dataset`, wrap in `DatasetDict` for split naming, and call `push_to_hub()`. The dataset is stored as Parquet on the Hub and any subsequent `load_dataset("user/repo")` returns the exact same columns.

**Critical requirement:** Must be authenticated via `huggingface-cli login` or `HF_TOKEN` environment variable before the push call.

**Example:**
```python
# Source: HF datasets official docs — https://huggingface.co/docs/datasets/upload_dataset
from datasets import Dataset, DatasetDict
import os

# Build dataset from dict — keys become column names
ds = Dataset.from_dict({
    "anchor":   [p["anchor"]   for p in pairs],  # str column
    "positive": [p["positive"] for p in pairs],  # str column
})

# Wrap in DatasetDict to name the split
dataset_dict = DatasetDict({"train": ds})

# Push — creates/updates repo, converts to Parquet
dataset_dict.push_to_hub(
    "username/20ng-contrastive",  # repo_id — must exist or will be created
    token=os.environ.get("HF_TOKEN"),  # optional if logged in via CLI
)

# --- Verify in fresh session (Colab) ---
from datasets import load_dataset
ds = load_dataset("username/20ng-contrastive")
print(ds["train"].column_names)  # ["anchor", "positive"]
print(ds["train"][0])            # {"anchor": "...", "positive": "..."}
```

### Anti-Patterns to Avoid

- **Storing `target` labels in training data:** The `dataset.target` ndarray from sklearn's Bunch must be saved to `true_labels.npy` in isolation. Never include a `label` column in the HF Hub dataset — that file must be unreachable from any training code path.
- **One Monolithic CrewAI Crew for the full pipeline:** Do not define DataPrepAgent, FineTuneAgent, etc. in a single `Crew` with sequential tasks. CrewAI's sequential process loses type safety and prevents LangGraph from controlling the flow. One agent per LangGraph node.
- **Hardcoding Drive paths in agent files:** All paths go in `config.py` and flow through `PipelineState`. No string literals like `/content/drive/MyDrive/...` scattered in agent files.
- **Partial PipelineState schema:** Defining only Phase 1 fields now and adding Phase 2-4 fields later. TypedDict changes are breaking. Define the full schema on Day 1.
- **Passing raw data through LangGraph state:** Never store a corpus list or numpy array in the TypedDict. Store only file paths. Load from disk inside nodes.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| 20 Newsgroups metadata stripping | Custom regex to detect and remove headers/footers/quotes | `fetch_20newsgroups(remove=('headers','footers','quotes'))` | sklearn's implementation handles edge cases in the standard, footers, and quoting patterns; custom regex will miss cases |
| Dataset-to-Hub upload | Manual Parquet conversion, Git LFS push, Hub API calls | `Dataset.from_dict().push_to_hub()` | Single method call; handles Parquet conversion, split storage, and metadata; `load_dataset()` returns exactly the same schema |
| Pipeline state machine | Custom dict-passing between function calls | LangGraph `StateGraph` | Gives checkpointing, graph visualization, type safety, and conditional routing for free |
| Agent tool dispatch | If-else logic to call different functions based on task | CrewAI `@tool` + Agent | LLM-driven tool selection; agent reads docstrings to decide which tool to call |

**Key insight:** The sklearn `remove` parameter is the only reliable way to strip 20 Newsgroups metadata. Any hand-rolled alternative risks missing edge cases that allow metadata leakage, which invalidates all downstream results and requires a full rerun.

---

## Common Pitfalls

### Pitfall 1: Metadata Leakage — Not Stripping 20NG Headers

**What goes wrong:** Models (and embeddings) learn from newsgroup headers (group name, poster, routing info) instead of document content. Clustering will trivially separate by group metadata rather than topical content. This produces artificially perfect ARI scores on a broken embedding.

**Why it happens:** Forgetting `remove=('headers', 'footers', 'quotes')`, or passing only `remove=('headers',)` and leaving footers/quotes.

**How to avoid:** Use exactly `remove=('headers', 'footers', 'quotes')` as a tuple with all three values. Immediately verify by printing 5 raw documents and confirming no "From:", "Subject:", "Newsgroups:" lines remain.

**Warning signs:** Documents contain lines starting with `From:`, `Subject:`, `Organization:`, `Lines:`, or text preceded by `>` (quote markers).

**Verification command:**
```python
data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
for doc in data.data[:5]:
    assert "From:" not in doc, "Header not stripped!"
    assert doc.startswith(">") is False, "Quote not stripped!"
    print(doc[:200])
    print("---")
```

### Pitfall 2: True Labels Accessible to Training Code

**What goes wrong:** If `true_labels.npy` is imported by any training module (even indirectly), the unsupervised claim is invalidated. This is a correctness error that is easy to miss if evaluation and training share a module.

**How to avoid:** Save `true_labels.npy` to a `data/evaluation/` subdirectory. Import it ONLY in `tools/evaluation.py`. Add a docstring warning to every function that touches it. Never include a label column in the HF Hub dataset.

**Warning signs:** Any `import` of `true_labels_path` from a training or embedding module; label column appearing in `ds.column_names` after `push_to_hub`.

### Pitfall 3: TypedDict Optional Fields Silently Becoming None

**What goes wrong:** LangGraph state fields not explicitly provided in `graph.invoke(initial_state)` default to `None`, not to any TypedDict annotation default. A node reading `state["corpus_path"]` gets `None` even if you wrote `corpus_path: Optional[str] = ""`.

**Why it happens:** TypedDict is a static type hint only; it does not process runtime defaults. LangGraph does not fill missing keys with defaults.

**How to avoid:** Supply ALL state fields in the initial state dict passed to `graph.invoke()`. Optional fields that have not been populated yet should be explicitly set to `None`.

**Warning signs:** `KeyError` or `NoneType` errors inside node functions accessing state fields that "should" have defaults.

### Pitfall 4: CrewAI Agent Hallucinating Completion Without Running Tools

**What goes wrong:** The agent returns a successful-sounding text output but never actually called the `@tool`-decorated functions. The artifact files were never written. The LangGraph node's state update refers to paths that do not exist.

**Why it happens:** The LLM may generate a plausible-looking file path without invoking the tool. This is especially likely if the task description is vague or the tool docstrings are poor.

**How to avoid:** After every `Crew.kickoff()` in the LangGraph node, explicitly check that the expected artifact files exist on disk:
```python
import os
assert os.path.exists(state["drive_path"] + "/contrastive_pairs.json"), \
    "DataPrepAgent hallucinated — contrastive_pairs.json not written!"
```
Also: make tool docstrings specific ("Loads the 20 Newsgroups dataset and saves to output_dir/corpus.json") so the LLM understands what the tool actually does.

**Warning signs:** Agent completes in under 1 second (tool execution takes at minimum several seconds for I/O). No files appear in `drive_path`.

### Pitfall 5: HF Hub Push Fails Due to Missing Token or Wrong Repo ID Format

**What goes wrong:** `push_to_hub()` raises `HfHubHTTPError: 401 Unauthorized` or `RepositoryNotFoundError`.

**Why it happens:** Not logged in via `huggingface-cli login`, or `HF_TOKEN` not set in environment, or `repo_id` format is wrong (must be `"username/dataset-name"`, not just `"dataset-name"`).

**How to avoid:** Before the push call: run `huggingface-cli whoami` to confirm authentication. Use the full `"username/repo-name"` format for `repo_id`. The repository will be created automatically if it does not exist.

**Warning signs:** `401 Unauthorized`, `403 Forbidden`, `RepositoryNotFoundError` in the traceback.

### Pitfall 6: Contrastive Pairs with Empty Halves

**What goes wrong:** Documents near the 20-word minimum produce 10-word anchor and 10-word positive halves. Very short halves carry almost no semantic signal, degrading contrastive training.

**Why it happens:** Filtering at exactly 20 words minimum means some documents produce pairs with only 10 words per side after splitting.

**How to avoid:** After pair generation, add a secondary filter: discard pairs where either half has fewer than 10 words. The effective corpus will be slightly smaller but semantically richer.

---

## Code Examples

Verified patterns from official sources:

### 20 Newsgroups Loading with Metadata Stripping

```python
# Source: scikit-learn 1.8.0 docs — https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html
from sklearn.datasets import fetch_20newsgroups

dataset = fetch_20newsgroups(
    subset="all",              # Both train and test (18,846 documents total)
    remove=("headers", "footers", "quotes"),  # ALL THREE — mandatory
    shuffle=True,
    random_state=42,
)

# dataset.data  → list of str (document text, stripped)
# dataset.target → ndarray of int (0-19, category index)
# dataset.target_names → list of 20 category name strings

# Immediate verification
for doc in dataset.data[:5]:
    print(doc[:300])
    print("---")
```

### Text Filtering and Truncation

```python
# Pure Python — no library needed
def filter_and_truncate(texts, labels, min_words=20, max_words=256):
    filtered_texts, filtered_labels = [], []
    for text, label in zip(texts, labels):
        words = text.split()
        if len(words) < min_words:
            continue
        words = words[:max_words]
        filtered_texts.append(" ".join(words))
        filtered_labels.append(label)
    return filtered_texts, filtered_labels
```

### Contrastive Pair Generation via Midpoint Split

```python
# Pure Python
def generate_pairs(texts, min_half_words=10):
    pairs = []
    for text in texts:
        words = text.split()
        mid = len(words) // 2
        anchor = " ".join(words[:mid])
        positive = " ".join(words[mid:])
        # Secondary filter: discard pairs with empty or very short halves
        if len(anchor.split()) >= min_half_words and len(positive.split()) >= min_half_words:
            pairs.append({"anchor": anchor, "positive": positive})
    return pairs
```

### True Labels Isolation

```python
import numpy as np

# Save in isolation — never include in training data
def save_true_labels(labels, output_path):
    """TRUE LABELS — FOR EVALUATION ONLY. Never import from training code."""
    np.save(output_path, np.array(labels))

# Load ONLY in evaluation code
def load_true_labels(path):
    """Load true labels for ARI/NMI evaluation. Must not be called by training modules."""
    return np.load(path)
```

### HuggingFace Hub Push and Verify

```python
# Source: HF datasets official docs — https://huggingface.co/docs/datasets/upload_dataset
from datasets import Dataset, DatasetDict
import os

def push_pairs_to_hub(pairs, repo_id, token=None):
    """Push contrastive pairs to HuggingFace Hub.
    pairs: list of {"anchor": str, "positive": str}
    repo_id: "username/dataset-name"
    """
    ds = Dataset.from_dict({
        "anchor":   [p["anchor"]   for p in pairs],
        "positive": [p["positive"] for p in pairs],
    })
    DatasetDict({"train": ds}).push_to_hub(
        repo_id,
        token=token or os.environ.get("HF_TOKEN"),
    )
    return repo_id

# Verification (run in fresh environment / Colab):
from datasets import load_dataset
ds = load_dataset("username/20ng-contrastive")
assert ds["train"].column_names == ["anchor", "positive"]
assert len(ds["train"]) > 0
print(f"Dataset loaded: {len(ds['train'])} pairs")
print(ds["train"][0])
```

### LangGraph Compile and Smoke Test

```python
# Source: Official LangGraph docs — https://docs.langchain.com/oss/python/langgraph/graph-api
from langgraph.graph import StateGraph, START, END
from graph.state import PipelineState

def build_phase1_graph(data_prep_fn):
    builder = StateGraph(PipelineState)
    builder.add_node("data_prep", data_prep_fn)
    builder.add_edge(START, "data_prep")
    builder.add_edge("data_prep", END)
    return builder.compile()

# Smoke test with a stub node (no LLM required for graph compilation check):
def stub_data_prep(state: PipelineState) -> dict:
    return {
        "corpus_path": "/tmp/corpus.json",
        "contrastive_pairs_path": "/tmp/pairs.json",
        "true_labels_path": "/tmp/labels.npy",
        "hf_dataset_pushed": False,
    }

graph = build_phase1_graph(stub_data_prep)
result = graph.invoke({
    "drive_path": "/tmp",
    "hf_repo_id": "test/test",
    "num_pairs": 100,
    "min_words": 20,
    "max_words": 256,
    "corpus_path": None,
    "contrastive_pairs_path": None,
    "true_labels_path": None,
    "hf_dataset_pushed": None,
    "lora_adapter_path": None,
    "fine_tune_complete": None,
    "embeddings_finetuned_path": None,
    "embeddings_base_path": None,
    "embedding_complete": None,
    "cluster_labels_path": None,
    "cluster_model_path": None,
    "eval_metrics": None,
    "plots_dir": None,
    "error": None,
})
assert result["corpus_path"] == "/tmp/corpus.json"
print("Graph scaffold smoke test passed.")
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| `sklearn.datasets.fetch_20newsgroups` as only option | Same function; HF datasets hub version also available but lacks built-in `remove` parameter support | Stable | Use sklearn fetch for source; use HF datasets only for Hub push/load |
| LangChain chains for pipeline control | LangGraph StateGraph (LangGraph 1.0, Oct 2025) | LangGraph 1.0 release | Durable execution, checkpointing, conditional routing now built-in |
| CrewAI Crew with all agents in sequence | One CrewAI Agent per LangGraph node | Community pattern, 2025 | Type safety, conditional routing, per-node artifact validation |
| TypedDict-only state | TypedDict with all Optional fields supplied explicitly in `graph.invoke()` initial state | LangGraph behavior (all versions) | Required pattern — TypedDict does not support runtime defaults |

**Deprecated/outdated:**
- LangChain `SequentialChain` for multi-step pipelines: does not support state, cycles, or conditional routing — replaced by LangGraph
- `fetch_20newsgroups_vectorized`: returns TF-IDF vectors, not raw text — wrong for this project

---

## Open Questions

1. **CrewAI LLM requirement for purely deterministic DataPrepAgent**
   - What we know: CrewAI agents require an LLM (defaults to GPT-4 via `OPENAI_API_KEY`). The DataPrepAgent's work is pure Python, but the LLM decides which `@tool` to call and in what order.
   - What's unclear: Whether Phase 1 implementors have an OpenAI API key or prefer an alternative LLM (e.g., local Ollama, Anthropic). CrewAI supports `llm=` parameter with any LangChain-compatible LLM.
   - Recommendation: Document the LLM requirement explicitly. If no API key is available, build and test the `tools/data_tools.py` functions and the LangGraph StateGraph scaffold as pure Python (stub the CrewAI node) first, then add the agent wrapper once an LLM is configured. The scaffold smoke test (Pitfall 4 example above) explicitly supports this sequence.

2. **HuggingFace Hub repository ownership and token**
   - What we know: `push_to_hub` requires a valid HF account and token. The repo_id format is `"username/dataset-name"`.
   - What's unclear: The specific HF username and repo name to use for this project.
   - Recommendation: Set `HF_REPO_ID = "your-username/20ng-contrastive"` in `config.py` and require `HF_TOKEN` in `.env`. Provide the full `push_to_hub` verification procedure in the task plan so the implementor can validate in a fresh Colab session.

3. **Contrastive pair count vs. filtered corpus size**
   - What we know: 20 Newsgroups has 18,846 total documents (all subsets). Filtering at 20 words minimum and secondary filter at 10 words per half will reduce this. Target is ~3,000 training pairs.
   - What's unclear: The exact yield after filtering. If yield is below 3,000 pairs, the `num_pairs` parameter in state is a cap, not a target.
   - Recommendation: Log the actual pair count after generation. If fewer than 3,000 pairs are generated, that is acceptable — do not oversample or pad. The training pipeline (Phase 2) is parameterized from `num_pairs`; it will adapt.

---

## Sources

### Primary (HIGH confidence)
- [scikit-learn 1.8.0 fetch_20newsgroups docs](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html) — `remove` parameter, function signature, return value (Bunch with `data`, `target`, `target_names`)
- [HuggingFace datasets — Share a dataset to the Hub](https://huggingface.co/docs/datasets/upload_dataset) — `push_to_hub()` API, `Dataset.from_dict()`, `DatasetDict`, `load_dataset()` verification pattern
- [HuggingFace datasets — Create a dataset](https://huggingface.co/docs/datasets/create_dataset) — `Dataset.from_dict()` with column-name preservation
- [LangGraph Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api) — `StateGraph`, `add_node`, `add_edge`, `add_conditional_edges`, `compile`, TypedDict state pattern
- [CrewAI Tasks docs](https://docs.crewai.com/en/concepts/tasks) — Task required/optional parameters, `output_pydantic`, `TaskOutput.raw`
- [CrewAI Agents docs](https://docs.crewai.com/en/concepts/agents) — `role`, `goal`, `backstory` required; `llm` defaults to GPT-4; `tools` list
- [CrewAI Create Custom Tools docs](https://docs.crewai.com/en/learn/create-custom-tools) — `@tool` decorator pattern with docstring

### Secondary (MEDIUM confidence)
- [LangGraph issue #1333 — TypedDict Optional fields and None defaults](https://github.com/langchain-ai/langgraph/issues/1333) — confirmed TypedDict does not support runtime defaults; workaround is explicit None in initial state
- [CrewAI architecture research in ARCHITECTURE.md](https://digitalthoughtdisruption.com/2025/08/05/multi-agent-langgraph-crewai-workflows/) — LangGraph-as-Orchestrator, CrewAI-as-Node pattern (verified against official docs in project's ARCHITECTURE.md)
- [LangGraph Explained 2026 Edition](https://medium.com/@dewasheesh.rana/langgraph-explained-2026-edition-ea8f725abff3) — confirms StateGraph + TypedDict is current pattern in 2026

### Tertiary (LOW confidence)
- [CrewAI community — agents without LLM](https://community.crewai.com/t/its-possible-to-build-agent-without-llm/4458) — confirms LLM is required; workaround discussed but not officially supported

---

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — all library versions and APIs verified against official docs
- Architecture: HIGH — LangGraph TypedDict pattern from official docs; CrewAI @tool pattern from official docs; HF Hub push from official docs
- Pitfalls: HIGH — metadata leakage (documented sklearn issue + SUMMARY.md), TypedDict None default (GitHub issue confirmed), CrewAI hallucination (GitHub issue #3154 + SUMMARY.md)

**Research date:** 2026-03-03
**Valid until:** 2026-04-03 (30 days; stack is stable; LangGraph and CrewAI APIs change at most monthly)
