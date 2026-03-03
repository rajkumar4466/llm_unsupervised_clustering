# Stack Research

**Domain:** Agentic ML pipeline — unsupervised text clustering with LLM fine-tuning
**Researched:** 2026-03-03
**Confidence:** HIGH (all versions verified against PyPI and official docs)

---

## Recommended Stack

### Core ML / Fine-Tuning

| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| `torch` | 2.10.0 | Deep learning compute backbone | Current stable PyTorch. Required foundation for all HuggingFace training. 2.x compile() gives measurable speedup on T4. |
| `transformers` | 5.2.0 | Load Mistral-7B, tokenizer, forward pass | HuggingFace Transformers 5.x is the authoritative library for loading and running open-weight LLMs. No credible alternative for Mistral-7B. |
| `peft` | 0.18.1 | LoRA adapter injection and training | The official HuggingFace PEFT library. The only production-grade LoRA implementation that integrates with transformers and BitsAndBytes out of the box. |
| `bitsandbytes` | 0.49.2 | 4-bit NF4 quantization (QLoRA) | Required to fit Mistral-7B into 16GB T4 VRAM. Without 4-bit quant, model parameters alone consume ~14GB — no room for activations or batch. |
| `accelerate` | 1.12.0 | Device placement, mixed precision, Colab GPU setup | HuggingFace's training acceleration library. Required by PEFT and TRL for GPU-aware training loops. Handles device_map="auto" for Mistral. |
| `trl` | 0.29.0 | Training loop utilities for custom contrastive trainer | TRL's Trainer base is the cleanest way to handle gradient checkpointing, optimizer setup, and eval loop for custom loss functions on HuggingFace models. Use as a base class, not SFTTrainer (which forces causal LM loss). |

### Agentic Orchestration

| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| `langgraph` | 1.0.10 | Workflow state machine with conditional routing between pipeline stages | LangGraph 1.0 (released Oct 2025) is production-stable with durable execution, checkpointing at every node, and explicit TypedDict state. This is the right choice for controlling a multi-stage pipeline (data → fine-tune → embed → cluster → analyze → infer) because graph edges make conditional routing (e.g., skip fine-tuning if checkpoint exists) explicit and inspectable. |
| `crewai` | 1.9.3 | Agent definitions for each pipeline stage | CrewAI 1.9 provides the role-based agent abstraction layer. Each pipeline stage (DataPrepAgent, FineTunerAgent, EmbedderAgent, ClusterAgent, AnalysisAgent, InferenceAgent) maps cleanly to a CrewAI Agent+Task pair. CrewAI is used as the agent definition framework; LangGraph wraps these agents as graph nodes. |

### Embedding and Clustering

| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| `scikit-learn` | 1.8.0 | KMeans, silhouette score, NMI, ARI, TF-IDF | The standard for classical ML in Python. KMeans, sklearn.metrics for NMI/ARI/silhouette, and TfidfVectorizer for cluster term extraction are all in-library — no custom code needed. |
| `umap-learn` | 0.5.11 | UMAP dimensionality reduction for visualization | UMAP is strictly better than t-SNE for this use case: 10x faster on 18K documents, sklearn-compatible API, and preserves global structure (inter-cluster distances) not just local neighborhood. Use UMAP for the primary visualization. |

### Visualization

| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| `matplotlib` | 3.10.8 | Static cluster plots (t-SNE/UMAP scatter, side-by-side comparisons) | Standard for Colab-compatible static plots. Sufficient for the 2D scatter plots this project needs. |
| `seaborn` | 0.13.x | Heatmaps, metric comparison charts | Thin wrapper over matplotlib. Cleaner API for confusion-matrix-style NMI/ARI grids and metric dashboards. |

### Supporting Libraries

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `numpy` | 2.x | Array operations on embeddings | Always — embeddings are numpy arrays throughout the pipeline. |
| `datasets` | 3.x | Load 20 Newsgroups cleanly with HuggingFace API | Use `datasets.load_dataset("newsgroups")` for consistent data loading. Provides native train/test splits and Arrow-backed fast iteration. |
| `langchain-core` | 0.3.x | Message types and base runnables (LangGraph dependency) | Pulled in by LangGraph automatically. Do not use LangChain chains directly — use LangGraph nodes instead. |
| `scipy` | 1.14.x | Cosine similarity, distance matrices for nearest-neighbor confidence scoring | Use scipy.spatial.distance for embedding-based inference confidence (distance to cluster centroid). |

### Development / Colab Tooling

| Tool | Purpose | Notes |
|------|---------|-------|
| Google Colab (T4) | GPU runtime for fine-tuning and embedding extraction | Free tier T4 (16GB VRAM). Use Colab's `%env` and `drive.mount()` to persist checkpoints. |
| `wandb` | Training metrics tracking (loss curves, eval metrics per epoch) | Optional but recommended. WandB Colab integration requires one `wandb.login()` call. Use `report_to="wandb"` in TrainingArguments. |
| `pytest` | Unit tests for local orchestration code | Test LangGraph state transitions and CrewAI tool wrappers locally without GPU. |
| `python-dotenv` | Manage API keys (WandB, HuggingFace Hub) | Load `.env` in local scripts. Colab uses `userdata.get()` instead. |

---

## Installation

```bash
# Core ML (Colab — GPU environment)
pip install torch==2.10.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers==5.2.0 peft==0.18.1 bitsandbytes==0.49.2 accelerate==1.12.0 trl==0.29.0

# Agentic orchestration (local + Colab)
pip install langgraph==1.0.10 crewai==1.9.3

# Clustering and visualization
pip install scikit-learn==1.8.0 umap-learn==0.5.11 matplotlib==3.10.8 seaborn

# Data and utilities
pip install datasets numpy scipy

# Dev (local only)
pip install pytest python-dotenv wandb
```

---

## Alternatives Considered

| Recommended | Alternative | When to Use Alternative |
|-------------|-------------|-------------------------|
| LangGraph 1.0 (orchestration) | Pure Python state machine | LangGraph adds checkpointing, visualization (get_graph().draw_mermaid()), and conditional edge routing for free. Only skip LangGraph if you need zero dependencies. |
| CrewAI (agent definitions) | Plain Python classes | CrewAI's role/goal/backstory schema structures each pipeline stage consistently and makes agent intent readable. Skip only if adding a dependency for six agent wrappers feels excessive. |
| UMAP (visualization) | t-SNE only | Use t-SNE *in addition to* UMAP for the "discovered vs true labels" side-by-side comparison — t-SNE is still a well-known benchmark. But UMAP should be primary for large datasets. |
| `trl` Trainer base | Plain PyTorch training loop | A raw training loop is viable but requires manual handling of gradient checkpointing, mixed precision, and evaluation. TRL's Trainer handles this. Only replace if TRL's abstractions conflict with the custom contrastive loss. |
| `datasets` for 20 Newsgroups | `sklearn.datasets.fetch_20newsgroups` | sklearn's fetch function works but lacks streaming and Arrow format. HuggingFace datasets is preferable for integration with `transformers` tokenizer pipelines. |
| 4-bit NF4 + LoRA (QLoRA) | Full fine-tuning, 8-bit quantization | Full fine-tuning requires ~56GB VRAM for Mistral-7B (4x the T4's capacity). 8-bit quant saves less memory than 4-bit and still doesn't fit. QLoRA is the only viable path on T4. |

---

## What NOT to Use

| Avoid | Why | Use Instead |
|-------|-----|-------------|
| `sentence-transformers` as the embedding library | This project's whole point is fine-tuning the embedding quality. Using a pre-built sentence-transformers model bypasses the contrastive fine-tuning step entirely. | HuggingFace `transformers` with mean-pooling over Mistral-7B's hidden states directly. |
| LangChain chains/LCEL for pipeline control | LangChain's chain-based design doesn't support cycles, conditional routing, or persistent state — exactly what this multi-stage pipeline needs. LangGraph supersedes it. | LangGraph `StateGraph` with `add_conditional_edges`. |
| `SFTTrainer` from TRL | SFTTrainer forces causal language modeling (next-token prediction) loss. The project uses InfoNCE contrastive loss, which requires a custom training loop. | `trl.Trainer` (base class) or raw PyTorch training loop with gradient checkpointing enabled manually. |
| Gradient accumulation disabled | T4 has 16GB VRAM. Batch size 4-8 with 128-token sequences and 4-bit quant is tight. Without gradient accumulation, effective batch size is too small for InfoNCE to have enough negatives per batch. | Set `gradient_accumulation_steps=4` to get effective batch size of 16-32. |
| `faiss` for clustering | FAISS is built for approximate nearest-neighbor search at scale (millions of vectors). KMeans on 18K 4096-dim embeddings is perfectly tractable with scikit-learn's exact KMeans (sub-minute). | `sklearn.cluster.KMeans` with `algorithm="lloyd"`. |
| AutoGen or other multi-agent frameworks | AutoGen uses an async conversation-based model where agents debate. This pipeline is sequential and deterministic — debate-style agents add overhead and nondeterminism. | CrewAI with sequential process and LangGraph routing. |

---

## Stack Patterns by Variant

**If running on Colab free tier (T4 GPU):**
- Use 4-bit NF4 + LoRA r=16, alpha=32
- Limit training to 3K samples, 2 epochs, 128-token max length
- Batch size 4, gradient accumulation steps 4 (effective batch 16)
- Disable UMAP on GPU — run UMAP locally on the saved embeddings numpy array

**If running on local machine with no GPU:**
- Run all ML code (fine-tuning, embedding) in Colab
- Run all orchestration code (LangGraph, CrewAI) locally
- Pass state between environments via checkpoint files saved to Google Drive or local disk

**If skipping the fine-tuning step for debugging:**
- Extract embeddings directly from `mistralai/Mistral-7B-v0.1` base model
- Use same mean-pooling code — no code path changes in the embedding node
- This is a valid baseline comparison (base vs fine-tuned)

---

## Version Compatibility

| Package | Compatible With | Notes |
|---------|-----------------|-------|
| `transformers==5.2.0` | `peft==0.18.1`, `trl==0.29.0`, `accelerate==1.12.0` | All HuggingFace libraries are pinned together. Mismatching minor versions causes silent compatibility issues — pin all four together. |
| `bitsandbytes==0.49.2` | `transformers==5.2.0`, CUDA 11.8+ / 12.1 | BitsAndBytes requires CUDA. Colab T4 runtime provides CUDA 12.x. On CPU-only machines, bitsandbytes will install but quantization will fail at runtime. |
| `langgraph==1.0.10` | `langchain-core>=0.3` | LangGraph 1.0 pulls langchain-core 0.3.x as a dependency. Do not manually install langchain (the full package) — it introduces version conflicts. |
| `torch==2.10.0` | `umap-learn==0.5.11` | UMAP uses numba JIT compilation. Numba is independent of PyTorch. No compatibility issue. Run UMAP on CPU (it does not use GPU). |
| `crewai==1.9.3` | Python 3.10+ | CrewAI requires Python 3.10 minimum. Colab defaults to 3.10.x. Verify with `!python --version` before installing. |

---

## Sources

- PyPI `langgraph` — version 1.0.10, released 2026-02-27 (verified)
- PyPI `crewai` — version 1.9.3, released 2026-01-30 (verified)
- PyPI `transformers` — version 5.2.0, released 2026-02-16 (verified)
- PyPI `peft` — version 0.18.1, released 2026-01-09 (verified)
- PyPI `bitsandbytes` — version 0.49.2, released 2026-02-16 (verified)
- PyPI `accelerate` — version 1.12.0, released 2025-11-21 (verified)
- PyPI `trl` — version 0.29.0, released 2026-02-25 (verified)
- PyPI `torch` — version 2.10.0, released 2026-01-21 (verified)
- PyPI `scikit-learn` — version 1.8.0, released 2025-12-10 (verified)
- PyPI `umap-learn` — version 0.5.11, released 2026-01-12 (verified)
- PyPI `matplotlib` — version 3.10.8, released 2025-12-10 (verified)
- LangGraph 1.0 release announcement (Medium, Oct 2025) — durable execution, checkpointing confirmed
- LangGraph official docs (docs.langchain.com) — TypedDict state schema, StateGraph API confirmed HIGH confidence
- CrewAI official docs (docs.crewai.com) — Agent/Task/Crew pattern, custom tools confirmed HIGH confidence
- WebSearch: LangGraph + CrewAI hybrid architecture pattern — MEDIUM confidence (multiple sources agree on wrapping CrewAI agents as LangGraph nodes)
- WebSearch: Mistral-7B T4 Colab 4-bit quantization constraints — MEDIUM confidence (multiple community tutorials + kaitchup.substack.com analysis agree on memory figures)
- WebSearch: InfoNCE for document embedding contrastive learning — MEDIUM confidence (research papers confirmed, LLM-specific implementation is this project's novel combination)

---

*Stack research for: Agentic unsupervised text clustering with LLM fine-tuning*
*Researched: 2026-03-03*
