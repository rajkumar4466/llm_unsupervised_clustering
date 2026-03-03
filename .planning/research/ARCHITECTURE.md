# Architecture Research

**Domain:** Agentic ML pipeline — unsupervised text clustering with LLM fine-tuning
**Researched:** 2026-03-03
**Confidence:** MEDIUM (LangGraph and CrewAI specifics verified via official docs and multiple sources; combined integration pattern is MEDIUM because it is emerging rather than canonically established)

## Standard Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Local Orchestration Layer                        │
│                                                                          │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                   LangGraph StateGraph (Workflow Controller)       │  │
│  │                                                                    │  │
│  │   START → [data_prep] → [fine_tuning] → [embedding] →            │  │
│  │           [clustering] → [analysis] → [inference] → END          │  │
│  │                ↑                                                   │  │
│  │         conditional edges (error routing, retry loops)            │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│         │             │             │             │            │         │
│         ▼             ▼             ▼             ▼            ▼         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │ DataPrep │  │FineTune  │  │Embedding │  │Cluster   │  │Analysis  │ │
│  │  Agent   │  │  Agent   │  │  Agent   │  │  Agent   │  │  Agent   │ │
│  │(CrewAI)  │  │(CrewAI)  │  │(CrewAI)  │  │(CrewAI)  │  │(CrewAI)  │ │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  └──────────┘ │
│                                                                          │
│  Shared State Object (TypedDict):                                        │
│  { corpus, train_pairs, model_path, embeddings, labels, metrics, ... }  │
└─────────────────────────────────────────────────────────────────────────┘
          │                │                                │
          │    file I/O    │     file I/O                   │ file I/O
          ▼                ▼                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      Artifact Store (Google Drive)                       │
│                                                                          │
│  corpus.json   contrastive_pairs.json   lora_adapter/   embeddings.npy  │
│  cluster_labels.npy   eval_metrics.json   plots/   cluster_model.pkl    │
└─────────────────────────────────────────────────────────────────────────┘
          │                │
          ▼                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    Colab GPU Runtime (T4, 16GB VRAM)                     │
│                                                                          │
│  fine_tuning.ipynb                embedding_extraction.ipynb            │
│  (Mistral-7B + LoRA + NF4 quant)  (mean-pool hidden states → .npy)     │
│                                                                          │
│  Triggered by: agents writing a "trigger" sentinel file to Drive,       │
│  or by direct notebook execution. Outputs written back to Drive.        │
└─────────────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| LangGraph StateGraph | Workflow controller — manages node sequencing, conditional routing, shared state | Python TypedDict state + `StateGraph`, `add_node`, `add_conditional_edges`, `.compile()` |
| DataPrep Agent (CrewAI) | Load 20 Newsgroups, strip headers/footers, tokenize, generate contrastive pairs | Python + HuggingFace `datasets`, writes `corpus.json` and `contrastive_pairs.json` to Drive |
| FineTune Agent (CrewAI) | Trigger Colab notebook execution, wait for completion sentinel, verify artifacts | Agent polls Drive for `fine_tuning_complete.sentinel`; notebook does actual GPU work |
| Embedding Agent (CrewAI) | Trigger embedding extraction notebook, collect `.npy` result | Similar sentinel pattern; notebook mean-pools hidden states from LoRA-loaded model |
| Cluster Agent (CrewAI) | K-Means with automatic K selection (elbow + silhouette), persist labels and model | `sklearn` locally; loads `embeddings.npy` from Drive |
| Analysis Agent (CrewAI) | TF-IDF top terms per cluster, t-SNE/UMAP visualization, ARI/NMI evaluation | `sklearn`, `umap-learn`, `matplotlib`; writes plots and `eval_metrics.json` |
| Inference Agent (CrewAI) | Wrap final model as a local inference function; embed new text and assign cluster | Loads LoRA adapter + cluster model; returns `{cluster_id, confidence}` |
| Colab Notebooks | GPU-intensive work: fine-tuning, embedding extraction | HuggingFace Transformers + PEFT + BitsAndBytes; writes artifacts to mounted Drive |
| Artifact Store (Drive) | Durable shared storage bridging local orchestrator and Colab GPU runtime | Google Drive (mounted in Colab via `drive.mount`; accessed locally via Drive sync or `gdown`) |

## Recommended Project Structure

```
llm_unsupervised_clustering/
├── graph/
│   ├── __init__.py
│   ├── state.py            # TypedDict definition for LangGraph shared state
│   ├── workflow.py         # StateGraph construction, add_node, add_conditional_edges, compile
│   └── routing.py          # Conditional edge functions (error checks, skip logic)
│
├── agents/
│   ├── __init__.py
│   ├── data_prep_agent.py      # CrewAI Agent + Task for data loading and pair generation
│   ├── fine_tune_agent.py      # CrewAI Agent + Task for Colab trigger/poll
│   ├── embedding_agent.py      # CrewAI Agent + Task for embedding extraction trigger/poll
│   ├── cluster_agent.py        # CrewAI Agent + Task for K-Means + K selection
│   ├── analysis_agent.py       # CrewAI Agent + Task for visualization and evaluation
│   └── inference_agent.py      # CrewAI Agent + Task for inference endpoint wrapper
│
├── notebooks/
│   ├── fine_tuning.ipynb       # Runs on Colab T4: Mistral-7B + LoRA + NF4 + InfoNCE
│   └── embedding_extraction.ipynb  # Runs on Colab T4: load LoRA, mean-pool, save .npy
│
├── tools/
│   ├── __init__.py
│   ├── drive_io.py         # Helpers: upload to Drive, download from Drive, check sentinel
│   ├── clustering.py       # K-Means, elbow method, silhouette scoring
│   ├── evaluation.py       # ARI, NMI, silhouette — works from true labels (held-out only)
│   └── visualization.py    # t-SNE, UMAP, side-by-side cluster vs true-label plots
│
├── data/
│   └── .gitkeep            # Populated at runtime; not committed
│
├── artifacts/
│   └── .gitkeep            # Local mirror of Drive artifacts; not committed
│
├── main.py                 # Entry point: compile graph, invoke workflow
├── config.py               # Constants: Drive paths, model name, LoRA config, token limits
└── requirements.txt
```

### Structure Rationale

- **graph/**: Keeps LangGraph wiring isolated. `state.py` is the single source of truth for what flows between nodes. Changes to the pipeline shape happen only here.
- **agents/**: One file per CrewAI agent keeps roles clear and independently testable. Each file exports an agent + task pair that the graph layer assembles.
- **notebooks/**: GPU notebooks are first-class, not afterthoughts. They share the same Drive path conventions as the agents to enable the file-based handoff.
- **tools/**: Pure Python utilities with no LangGraph or CrewAI imports. This makes them testable in isolation and reusable across agents.
- **data/ and artifacts/**: Runtime-only, not committed. Drive is the durable store; these are local caches.

## Architectural Patterns

### Pattern 1: LangGraph-as-Orchestrator, CrewAI-as-Node

**What:** Each LangGraph node is a thin wrapper that instantiates a CrewAI `Agent` + `Task`, calls `Crew([agent]).kickoff()`, and returns a state update. LangGraph manages sequencing and conditional routing; CrewAI manages role framing, task description, and output parsing.

**When to use:** When you want the conceptual clarity of role-based agents (CrewAI) but need deterministic execution ordering and explicit state propagation (LangGraph). This project is a learning exercise in both frameworks, so using both is a requirement.

**Trade-offs:** Adds two abstraction layers where one could suffice. The overhead is acceptable for learning purposes; in pure production, you would pick one.

**Example:**
```python
# graph/workflow.py
from langgraph.graph import StateGraph, START, END
from agents.data_prep_agent import run_data_prep
from agents.fine_tune_agent import run_fine_tune
from graph.state import PipelineState
from graph.routing import check_fine_tune_complete

workflow = StateGraph(PipelineState)
workflow.add_node("data_prep", run_data_prep)
workflow.add_node("fine_tuning", run_fine_tune)
workflow.add_edge(START, "data_prep")
workflow.add_conditional_edges(
    "data_prep",
    check_fine_tune_complete,   # returns "fine_tuning" or "error"
    {"fine_tuning": "fine_tuning", "error": END}
)
workflow.add_edge("fine_tuning", END)
graph = workflow.compile()
```

```python
# agents/data_prep_agent.py
from crewai import Agent, Task, Crew
from graph.state import PipelineState

def run_data_prep(state: PipelineState) -> dict:
    agent = Agent(
        role="Data Engineer",
        goal="Load and preprocess 20 Newsgroups, generate contrastive pairs",
        backstory="Expert in NLP data pipelines",
    )
    task = Task(
        description=f"Load 20 Newsgroups, strip metadata, generate {state['num_pairs']} contrastive pairs. Save to Drive at {state['drive_path']}.",
        expected_output="Path to saved contrastive_pairs.json",
        agent=agent,
    )
    result = Crew(agents=[agent], tasks=[task]).kickoff()
    return {"contrastive_pairs_path": result.raw}
```

### Pattern 2: File-Based Handoff for Colab/Local Boundary

**What:** The local orchestrator cannot directly execute code on the Colab runtime. Instead, agents write input artifacts to Google Drive, a Colab notebook reads them, does GPU work, writes outputs back to Drive, and writes a sentinel file. The local agent polls until the sentinel appears, then reads the output artifact.

**When to use:** Whenever GPU work must happen in Colab but orchestration is local. This is the practical pattern given no local GPU.

**Trade-offs:** Manual and slow; sentinel polling adds latency. Acceptable for a batch pipeline with no real-time requirements. The notebooks must be executed manually or triggered via `papermill` / Colab API (advanced).

**Example:**
```python
# tools/drive_io.py
import time, os

def wait_for_sentinel(sentinel_path: str, poll_interval: int = 30, timeout: int = 3600):
    """Poll Google Drive mount for a sentinel file indicating Colab job completion."""
    elapsed = 0
    while elapsed < timeout:
        if os.path.exists(sentinel_path):
            return True
        time.sleep(poll_interval)
        elapsed += poll_interval
    raise TimeoutError(f"Sentinel not found after {timeout}s: {sentinel_path}")
```

### Pattern 3: Typed State Object as Pipeline Contract

**What:** A `TypedDict` (or Pydantic model) defines every field that flows between nodes. No node reads from files directly during graph execution — it reads from state. File I/O happens inside nodes and the result (path or in-memory object) is stored in state.

**When to use:** Always in LangGraph pipelines. This makes the data flow explicit, enables static analysis, and prevents "magic dictionary key" bugs.

**Trade-offs:** Requires upfront design of what state fields exist. Worth the investment — changing state shape later is cheap if it is centralized.

**Example:**
```python
# graph/state.py
from typing import TypedDict, Optional
import numpy as np

class PipelineState(TypedDict):
    # Configuration
    drive_path: str
    num_pairs: int
    max_seq_len: int

    # Artifact paths (populated as pipeline progresses)
    corpus_path: Optional[str]
    contrastive_pairs_path: Optional[str]
    lora_adapter_path: Optional[str]
    embeddings_path: Optional[str]
    cluster_labels_path: Optional[str]
    cluster_model_path: Optional[str]
    eval_metrics: Optional[dict]
    plots_dir: Optional[str]

    # Runtime flags
    fine_tune_complete: bool
    embedding_complete: bool
    error: Optional[str]
```

## Data Flow

### Pipeline Execution Flow

```
main.py: graph.invoke(initial_state)
    │
    ▼
[data_prep node]
    Reads:  20 Newsgroups via HuggingFace datasets
    Writes: corpus.json → Drive
            contrastive_pairs.json → Drive
    State:  { corpus_path, contrastive_pairs_path }
    │
    ▼
[fine_tuning node]
    Reads:  contrastive_pairs.json from Drive (written by data_prep)
    Action: Colab notebook fine_tuning.ipynb runs manually (or via papermill)
            Notebook loads pairs, trains Mistral-7B + LoRA, saves adapter
            Notebook writes lora_adapter/ to Drive + fine_tuning_complete.sentinel
    Agent:  polls sentinel, updates state when detected
    State:  { lora_adapter_path, fine_tune_complete: True }
    │
    ▼
[embedding node]
    Reads:  corpus.json + lora_adapter/ from Drive
    Action: Colab notebook embedding_extraction.ipynb
            Loads model with LoRA, mean-pools hidden states for all docs
            Writes embeddings.npy to Drive + embedding_complete.sentinel
    State:  { embeddings_path, embedding_complete: True }
    │
    ▼
[clustering node]  ← runs LOCALLY (sklearn, CPU)
    Reads:  embeddings.npy from Drive
    Action: K-Means (k=2..30), elbow + silhouette to find optimal K
            Saves cluster_labels.npy, cluster_model.pkl to Drive
    State:  { cluster_labels_path, cluster_model_path }
    │
    ▼
[analysis node]  ← runs LOCALLY
    Reads:  embeddings.npy, cluster_labels.npy, corpus.json
    Action: TF-IDF top terms per cluster
            t-SNE + UMAP visualization
            ARI + NMI vs 20NG true labels (evaluation only, not training)
            Silhouette score
    Writes: plots/*.png, eval_metrics.json to Drive
    State:  { eval_metrics, plots_dir }
    │
    ▼
[inference node]  ← runs LOCALLY
    Reads:  cluster_model.pkl, lora_adapter/ (loaded once)
    Action: wraps embed + predict as callable; validates on sample docs
    State:  { inference_ready: True }
    │
    ▼
END: return final state with all paths and metrics
```

### State Management

```
PipelineState (TypedDict)
    ↓ passed to each node as input
[Node Function] → reads needed fields → does work → returns partial state update
    ↓ LangGraph merges partial update back into shared state
PipelineState (updated)
    ↓ conditional edge function inspects state
Next Node (or ERROR branch)
```

### Key Data Flows

1. **Colab boundary crossing:** Local agent writes artifact to Google Drive mount → Colab notebook reads from same Drive path → Colab writes output + sentinel → local agent detects sentinel and reads output. This is the only cross-boundary communication mechanism.

2. **Embeddings as the central artifact:** `embeddings.npy` is the output of the GPU-heavy work and the input to everything that follows (clustering, visualization, evaluation, inference). It is the pivot point of the pipeline.

3. **State-only inter-node communication (within local runtime):** All local-to-local node communication happens through the LangGraph state object. File paths stored in state are the contract; actual reads happen inside each node.

## Scaling Considerations

| Scale | Architecture Adjustments |
|-------|--------------------------|
| Research / 1 user (current) | Monolithic state machine, sequential nodes, manual Colab notebook execution, Drive as artifact store |
| Team / 5-10 users | Add experiment tracking (MLflow or W&B), parameterize config via CLI, add retry logic in sentinel polling |
| Production / automated | Replace Colab with a proper GPU cloud job (GCP Vertex AI, Modal, RunPod); replace Drive with object storage (GCS/S3); add LangGraph checkpointing for durability |

### Scaling Priorities

1. **First bottleneck:** Colab session timeouts and manual notebook execution. Fix: automate notebook execution via `papermill` or Colab's execution API, or migrate GPU work to a serverless GPU provider (Modal, RunPod).
2. **Second bottleneck:** Large corpora — embeddings won't fit in memory for millions of documents. Fix: batch embedding extraction, use memory-mapped numpy arrays or a vector database (FAISS, ChromaDB).

## Anti-Patterns

### Anti-Pattern 1: Putting GPU Logic Inside LangGraph Nodes

**What people do:** Inline HuggingFace model loading and training directly inside a node function that runs on the local machine.

**Why it's wrong:** The local machine has no GPU. The training code will either fail or run on CPU for hours. The Colab/local split is architectural — it must be explicit.

**Do this instead:** Nodes that require GPU work write inputs to Drive and poll for outputs. The actual GPU code lives in notebooks, not in agent/node code.

### Anti-Pattern 2: Passing Raw Tensors or Large Arrays Through LangGraph State

**What people do:** Store `np.ndarray` (embeddings, ~18K x 4096 floats) directly in the LangGraph state TypedDict.

**Why it's wrong:** LangGraph state is serialized and stored for checkpointing. Large numpy arrays will cause serialization failures or memory bloat. The state will be slow to update.

**Do this instead:** Write large arrays to Drive as `.npy` files. Store only the file path in state. Nodes load from disk when needed.

### Anti-Pattern 3: One Monolithic CrewAI Crew for the Entire Pipeline

**What people do:** Define all 6 agents in a single `Crew` with sequential tasks and let CrewAI manage the full flow.

**Why it's wrong:** CrewAI's sequential process passes task outputs as strings to subsequent tasks, which loses type safety and structured data. It also prevents LangGraph from providing conditional routing (skip fine-tuning if adapter already exists, retry on error).

**Do this instead:** Each CrewAI agent+task pair lives inside its own LangGraph node. LangGraph owns the pipeline control flow. CrewAI handles role definition and task framing within each stage.

### Anti-Pattern 4: Hardcoding Drive Paths in Agents

**What people do:** Scatter `"/content/drive/MyDrive/project/..."` strings throughout agent and notebook files.

**Why it's wrong:** Path changes require edits across many files. Notebooks are not easily parameterized with hardcoded paths.

**Do this instead:** Centralize all paths in `config.py`. Pass paths via the LangGraph state object to agents. In notebooks, read the base path from a config cell at the top.

## Integration Points

### External Services

| Service | Integration Pattern | Notes |
|---------|---------------------|-------|
| Google Drive | Mount in Colab (`drive.mount`); sync locally via Drive desktop or `gdown` for downloads | Primary artifact store; is the only shared medium between local and Colab runtimes |
| HuggingFace Hub | `datasets` library for 20 Newsgroups; `transformers` + `peft` for Mistral-7B | Requires internet in Colab; model download is ~14GB for Mistral-7B in full precision (much less with 4-bit) |
| Google Colab | Manual notebook execution; Colab notebooks are not Python modules, cannot be imported | Boundary is file-based; treat Colab as a remote GPU job, not as importable code |

### Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| LangGraph nodes (local-to-local) | TypedDict state updates | Nodes return `dict` with only changed fields; LangGraph merges into full state |
| Local agent → Colab notebook | File written to Drive; sentinel file signals completion | One-way trigger; agent is passive (polling) while Colab runs |
| Colab notebook → local agent | Output artifact + sentinel written to Drive | Agent reads artifact path from state + sentinel check |
| CrewAI task → LangGraph state | Node wrapper converts `TaskOutput.raw` to typed state field | Explicit conversion at the boundary; never pass raw string through graph |

## Sources

- [LangGraph Overview — LangChain Docs](https://docs.langchain.com/oss/python/langgraph/overview) — HIGH confidence (official docs)
- [LangGraph Workflows and Agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — HIGH confidence (official docs)
- [CrewAI Tasks Concepts](https://docs.crewai.com/en/concepts/tasks) — HIGH confidence (official docs)
- [Designing Multi-Agent Workflows with LangGraph and CrewAI](https://digitalthoughtdisruption.com/2025/08/05/multi-agent-langgraph-crewai-workflows/) — MEDIUM confidence (verified against official docs; community article August 2025)
- [LangGraph Multi-Agent Orchestration Guide 2025 — Latenode Blog](https://latenode.com/blog/ai-frameworks-technical-infrastructure/langgraph-multi-agent-orchestration/langgraph-multi-agent-orchestration-complete-framework-guide-architecture-analysis-2025) — MEDIUM confidence (multiple sources agree)
- [LangGraph vs CrewAI — ZenML Blog](https://www.zenml.io/blog/langgraph-vs-crewai) — MEDIUM confidence (comparative analysis, community source)
- [Dealing with Files in Google Colab — Neptune.ai](https://neptune.ai/blog/google-colab-dealing-with-files) — MEDIUM confidence (practical guide, consistent with official Colab FAQ)
- [Definitive Guide to Agentic Frameworks 2026 — SoftMaxData](https://blog.softmaxdata.com/definitive-guide-to-agentic-frameworks-in-2026-langgraph-crewai-ag2-openai-and-more/) — LOW confidence (single source, WebSearch only; confirms framework positioning)

---
*Architecture research for: Unsupervised text clustering with LLM fine-tuning, LangGraph, CrewAI, Google Colab*
*Researched: 2026-03-03*
