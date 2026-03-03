# Project Research Summary

**Project:** LLM Unsupervised Clustering
**Domain:** Agentic ML pipeline — unsupervised text clustering with LLM fine-tuning (Mistral-7B + QLoRA + contrastive learning), orchestrated by LangGraph + CrewAI, running on Google Colab T4 GPU
**Researched:** 2026-03-03
**Confidence:** MEDIUM (stack HIGH; architecture and pitfalls MEDIUM; LangGraph+CrewAI integration pattern emerging)

---

## Executive Summary

This project is a research-grade ML pipeline that combines self-supervised contrastive fine-tuning of a generative LLM (Mistral-7B) with unsupervised K-Means clustering, wrapped in an agentic orchestration layer (LangGraph + CrewAI). The pipeline runs end-to-end on Google Colab's free T4 GPU and produces two concrete outputs: (1) a demonstration that contrastive fine-tuning meaningfully improves embedding-based clustering over a baseline, and (2) an inference endpoint that assigns new documents to discovered topic clusters. The recommended approach uses QLoRA (4-bit NF4 quantization + LoRA adapters) to make Mistral-7B trainable in 16GB VRAM, InfoNCE contrastive loss with self-supervised pairs derived from document splits, and a file-based handoff pattern between the local orchestrator and Colab GPU notebooks via Google Drive.

The agentic framework design has a clear layering: LangGraph owns workflow control, conditional routing, and typed shared state; CrewAI provides role-based agent abstractions that run inside each LangGraph node. This dual-framework architecture adds abstraction overhead but is a deliberate learning objective of the project — the frameworks complement rather than conflict with each other. The pipeline traverses six stages (data preparation, fine-tuning, embedding extraction, clustering, analysis, inference) with file-based handoffs at the two GPU-heavy stages. All other stages run locally using CPU-tractable sklearn and visualization libraries.

The most critical risks are: (1) trivial clustering on 20 Newsgroups metadata if headers are not stripped before any training — this invalidates all downstream results and is unrecoverable without rerunning everything; (2) CUDA OOM crashes from misconfigured 4-bit quantization that require exact configuration parameters; (3) contrastive representation collapse where the model finds a degenerate solution; and (4) CrewAI agents silently hallucinating task outputs rather than executing tools. All four are preventable with explicit guards built into Phase 1 and Phase 2 of the roadmap.

---

## Key Findings

### Recommended Stack

The core ML stack is well-established and fully pinned: PyTorch 2.10.0 + HuggingFace Transformers 5.2.0 + PEFT 0.18.1 + BitsAndBytes 0.49.2 + Accelerate 1.12.0 + TRL 0.29.0. These four HuggingFace libraries must be version-pinned together — mismatching minor versions causes silent compatibility failures. The agentic layer uses LangGraph 1.0.10 (production-stable as of October 2025, with durable execution and TypedDict state) and CrewAI 1.9.3 (role-based agent definitions). Clustering and evaluation use scikit-learn 1.8.0 with UMAP-learn 0.5.11 for visualization. QLoRA (4-bit NF4) is the only viable fine-tuning path on T4; full fine-tuning requires ~56GB VRAM (3.5x T4 capacity).

**Core technologies:**
- `torch==2.10.0` + `transformers==5.2.0`: LLM backbone and model loading — no credible alternative for Mistral-7B
- `peft==0.18.1` + `bitsandbytes==0.49.2`: QLoRA — the only path to fit Mistral-7B in 16GB VRAM
- `trl==0.29.0` (base Trainer, not SFTTrainer): Custom contrastive training loop — SFTTrainer forces next-token loss which is wrong for InfoNCE
- `langgraph==1.0.10`: Workflow state machine with conditional routing and checkpointing
- `crewai==1.9.3`: Role-based agent abstractions per pipeline stage (runs inside LangGraph nodes)
- `scikit-learn==1.8.0`: KMeans, silhouette, ARI, NMI, TF-IDF — all in one library
- `umap-learn==0.5.11`: Dimensionality reduction for visualization (faster and better global structure than t-SNE for 18K docs)
- `datasets==3.x`: HuggingFace dataset API for 20 Newsgroups — preferred over sklearn's fetch for Arrow-backed iteration

### Expected Features

All 15 table-stakes features are required for the pipeline to produce its stated output. None can be deferred. The feature dependency chain is strictly linear from data ingestion through inference, with QLoRA quantization as a hard prerequisite for fine-tuning on T4.

**Must have (table stakes — P1):**
- Data ingestion with aggressive metadata stripping (`remove=('headers', 'footers', 'quotes')`) — metadata leakage invalidates all results
- Contrastive pair generation via document midpoint splitting — self-supervised training signal
- 4-bit NF4 quantized Mistral-7B loading — required to fit in 16GB VRAM
- LoRA adapter training with InfoNCE contrastive loss (r=16, alpha=32, temp=0.05-0.07)
- Mean-pooled embedding extraction over non-padding tokens
- K-Means clustering with multi-metric K selection (silhouette + elbow + ARI sweep over K=10-30)
- Cluster evaluation with silhouette (internal), ARI and NMI against held-out true labels (never training)
- Dual UMAP/t-SNE visualization: discovered clusters vs. true labels side-by-side
- TF-IDF top-10 terms per cluster for semantic interpretation
- Base model vs. fine-tuned model comparison — validates contrastive training produced measurable improvement
- Inference endpoint: embed new document, find nearest centroid, return cluster ID
- CrewAI agent + task definitions for all 6 pipeline stages
- LangGraph linear state machine connecting all agents via TypedDict state

**Should have (differentiators — P2, add after P1 works):**
- Conditional LangGraph routing on silhouette threshold (re-trigger clustering or fine-tuning if quality below threshold) — demonstrates real LangGraph value beyond linear chain
- LangGraph checkpoint-and-resume (MemorySaver or SQLiteSaver) — essential given Colab's 90-minute idle timeout
- Per-cluster purity analysis and document count histogram — interpretive depth
- Training loss curve and embedding variance tracking — validates fine-tuning actually changed embedding geometry

**Defer (v2+):**
- Human-in-the-loop checkpoint (LangGraph `interrupt_before` pattern) — high complexity relative to current learning scope
- Multi-corpus pluggability (abstract DataIngestionAgent beyond 20 Newsgroups)
- Confidence scores on inference (cosine distance to centroid normalized to [0,1])

### Architecture Approach

The pipeline architecture has two distinct execution environments: a local Python process running LangGraph + CrewAI for orchestration, and Colab T4 notebooks for GPU-intensive work (fine-tuning and embedding extraction). These environments communicate exclusively through file-based handoffs via Google Drive: the local orchestrator writes input artifacts and reads output artifacts + sentinel files; Colab notebooks execute GPU work and write outputs + completion sentinels. All other pipeline stages (clustering, analysis, inference) run locally via CPU-only sklearn. The LangGraph TypedDict state stores only file paths, never raw tensors — large numpy arrays are always written to disk.

**Major components:**
1. `graph/state.py` — TypedDict PipelineState: single source of truth for all inter-node data contracts
2. `graph/workflow.py` — LangGraph StateGraph: node sequencing, conditional edges, compiled graph
3. `agents/*.py` — 6 CrewAI Agent+Task pairs (one file per stage): DataPrep, FineTune, Embedding, Cluster, Analysis, Inference
4. `notebooks/fine_tuning.ipynb` + `embedding_extraction.ipynb` — GPU notebooks on Colab T4
5. `tools/` — Pure Python utilities (Drive I/O, clustering, evaluation, visualization) with no LangGraph/CrewAI imports — independently testable
6. Google Drive — Durable shared artifact store bridging local and Colab runtimes

### Critical Pitfalls

1. **Metadata leakage in 20 Newsgroups** — Always load with `remove=('headers', 'footers', 'quotes')` from the very first line; verify by printing 5 stripped documents. Missing this invalidates all downstream results and requires rerunning from scratch. Must be locked in Phase 1 before any training.

2. **T4 OOM from misconfigured quantization** — Use the exact validated config: `bnb_4bit_quant_type="nf4"` (not fp4), `bnb_4bit_compute_dtype=torch.bfloat16` (not float16), `bnb_4bit_use_double_quant=True`, `per_device_train_batch_size=2`, `optim="paged_adamw_8bit"`. Validate on a 10-step smoke test before committing to a full training run.

3. **Contrastive representation collapse** — Monitor embedding variance (`embeddings.std()`) as a training callback; if it collapses below 0.01, stop training. Use temperature tau=0.05-0.07 (not <0.01), batch size >= 8 via gradient accumulation, LoRA on all four attention projections (q/k/v/o_proj).

4. **CrewAI agent hallucinating task outputs** — Validate every agent task by checking disk artifacts after each LangGraph node transition. An agent that "completes" in <1 second for a fine-tuning task is hallucinating. Use `output_pydantic` strict schemas and LangGraph routing that verifies artifact existence before proceeding.

5. **Colab runtime disconnection destroying training progress** — Checkpoint to Drive after every epoch using `save_strategy='epoch'`. Implement `resume_from_checkpoint=True`. Mount Drive and verify the mount before every training run. The 90-minute idle timeout runs even when training is printing output — only browser interaction resets it.

6. **Silhouette-only K selection finding wrong K** — Silhouette is biased toward fewer, larger clusters and will typically select K=5-8 instead of K=20. Always report silhouette + elbow + ARI across K=[10,15,20,25,30] and select K that maximizes ARI against held-out true labels.

---

## Implications for Roadmap

Based on research, the pipeline has clear sequential dependencies that dictate phase structure. GPU-heavy stages must be proven before building orchestration around them. Data quality gates must be established before any model training. The Colab/local boundary must be designed as a first-class architectural concern, not retrofitted.

### Phase 1: Data Preparation and Environment Setup
**Rationale:** Data quality is the most catastrophic risk — metadata leakage invalidates everything downstream and has HIGH recovery cost. The preprocessing pipeline and metadata stripping must be verified before any model work begins. Environment setup (Drive mounting, dependency installation, version pinning) must be verified separately before fine-tuning to isolate failure modes.
**Delivers:** Clean 20 Newsgroups corpus with metadata stripped and verified; contrastive pairs generated; all dependencies installed and version-pinned; Google Drive mounted and artifact paths confirmed.
**Addresses:** Data ingestion, text preprocessing, contrastive pair generation (table-stakes features)
**Avoids:** Pitfall 1 (metadata leakage), Pitfall 3 (OOM from environment misconfiguration)
**Research flag:** Standard patterns (HuggingFace datasets + sklearn 20NG). Skip research-phase.

### Phase 2: Fine-Tuning and Embedding Extraction (Colab GPU)
**Rationale:** The GPU notebooks are the hardest and most novel technical work. They must be built and validated before the orchestration layer is designed around them — the notebooks are the "ground truth" of what the agents need to trigger and monitor. A 10-step smoke test validates the QLoRA config before any full training run. Colab checkpointing must be confirmed working before any long run.
**Delivers:** Trained LoRA adapter saved to Drive; mean-pooled embeddings (.npy) for base model and fine-tuned model; training loss curve; embedding variance monitoring proving no collapse.
**Uses:** PyTorch 2.10.0, Transformers 5.2.0, PEFT 0.18.1, BitsAndBytes 0.49.2, TRL 0.29.0 (custom Trainer subclass for InfoNCE)
**Avoids:** Pitfall 2 (Colab disconnection), Pitfall 3 (T4 OOM), Pitfall 4 (contrastive collapse)
**Research flag:** The exact InfoNCE implementation and custom `compute_loss` override is the most novel technical detail. Warrants research-phase if implementation is blocked — but sufficient guidance exists in STACK.md and PITFALLS.md to proceed directly.

### Phase 3: Clustering and Evaluation
**Rationale:** Clustering runs locally and is entirely CPU-based sklearn — no GPU or framework integration required. This can be developed in parallel with Phase 2 notebook development using placeholder embeddings. The multi-metric K selection strategy (silhouette + elbow + ARI sweep) must be implemented here; it cannot be retrofitted later without re-running experiments.
**Delivers:** Cluster assignments (K-Means at optimal K), silhouette + ARI + NMI evaluation metrics, TF-IDF top-10 terms per cluster, UMAP + t-SNE side-by-side visualizations, base vs. fine-tuned comparison metrics.
**Uses:** scikit-learn 1.8.0, umap-learn 0.5.11, matplotlib 3.10.8, scipy
**Avoids:** Pitfall 5 (wrong K from silhouette-only selection), Pitfall 6 (t-SNE phantom clusters)
**Research flag:** Standard patterns (sklearn KMeans, silhouette, UMAP). Skip research-phase.

### Phase 4: Agent Integration (LangGraph + CrewAI)
**Rationale:** The orchestration layer wraps already-working pipeline stages. Building LangGraph + CrewAI on top of validated notebooks and local tools means integration issues are isolated to the framework wiring, not to ML correctness. The TypedDict state schema must be designed completely before writing any node — schema changes are breaking changes.
**Delivers:** Complete LangGraph StateGraph connecting all 6 CrewAI agents; file-based handoff to Colab notebooks (sentinel polling); typed state schema with artifact path tracking; per-node artifact existence validation.
**Uses:** langgraph 1.0.10, crewai 1.9.3, langchain-core 0.3.x
**Implements:** LangGraph-as-Orchestrator pattern; File-based handoff pattern; Typed state contract pattern
**Avoids:** Pitfall 7 (CrewAI agent hallucinations), Pitfall 8 (LangGraph state schema rigidity)
**Research flag:** The LangGraph + CrewAI hybrid pattern (CrewAI agents as LangGraph nodes with state handoff) is emerging and MEDIUM confidence. Warrants research-phase during planning to confirm the `Crew.kickoff()` → state update pattern is current for LangGraph 1.0 + CrewAI 1.9.

### Phase 5: Inference Endpoint and End-to-End Validation
**Rationale:** The inference endpoint validates the full pipeline claim — that a new document can be assigned to a discovered cluster. This is the last stage and depends on all saved artifacts (LoRA adapter + cluster model). End-to-end validation should test documents from 20NG categories NOT in training to verify generalization.
**Delivers:** Inference function (embed new text + find nearest centroid + return cluster ID); end-to-end pipeline run from raw text input to cluster assignment; generalization test on held-out categories.
**Uses:** Loaded LoRA adapter via PEFT, saved KMeans model (.pkl), scipy cosine distance
**Avoids:** Inference-only pitfall: testing only in-sample documents (must include out-of-sample docs)
**Research flag:** Standard patterns. Skip research-phase.

### Phase 6: Advanced Orchestration (P2 Features)
**Rationale:** Once the linear pipeline works end-to-end, the conditional routing and checkpointing features demonstrate the real value of LangGraph over a simple function chain. These are P2 features that add meaningful depth but are not required for the core learning claim.
**Delivers:** Conditional LangGraph edge that re-triggers clustering or fine-tuning if silhouette score is below threshold; LangGraph MemorySaver or SQLiteSaver checkpoint-and-resume; per-cluster purity analysis; training loss and embedding drift visualization.
**Uses:** LangGraph `add_conditional_edges`, LangGraph `MemorySaver`
**Research flag:** Conditional routing pattern is well-documented in LangGraph 1.0 official docs. Skip research-phase.

### Phase Ordering Rationale

- **Data quality gates first:** Metadata stripping must be verified before any fine-tuning because recovery from trivial clustering requires rerunning the entire GPU pipeline (HIGH recovery cost). This makes Phase 1 non-negotiable as the first phase.
- **GPU notebooks before orchestration:** The fine-tuning and embedding notebooks are the empirical core of the project. The LangGraph/CrewAI layer is orchestrating these notebooks — it must be built around working notebooks, not built optimistically with notebooks as unknowns.
- **Clustering before agent integration:** Clustering can be prototyped locally with placeholder embeddings while notebooks are being developed. This parallelism reduces total development time.
- **Linear agent integration before conditional routing:** A working linear StateGraph validates the state schema and node interactions before adding conditional edges, which interact with routing in non-obvious ways.
- **Inference last:** Inference depends on all other saved artifacts; it is naturally the final stage.

### Research Flags

Phases likely needing deeper research during planning:
- **Phase 4 (Agent Integration):** The LangGraph 1.0 + CrewAI 1.9 integration pattern — specifically how `Crew.kickoff()` task output maps to LangGraph state dict updates — is MEDIUM confidence (emerging pattern, documented in community sources but not official combined docs). Run `/gsd:research-phase` for Phase 4 to confirm current API before writing node wrappers.

Phases with standard patterns (skip research-phase):
- **Phase 1 (Data Prep):** scikit-learn 20 Newsgroups loading is extensively documented. Standard.
- **Phase 3 (Clustering/Evaluation):** sklearn KMeans, silhouette, UMAP are all well-documented with official examples.
- **Phase 5 (Inference):** No new frameworks — pure Python + saved artifacts.
- **Phase 6 (Advanced Orchestration):** LangGraph conditional edges and MemorySaver are documented in official LangGraph 1.0 docs.

---

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | All versions verified against PyPI with release dates. HuggingFace stack (transformers/peft/bitsandbytes/accelerate/trl) is authoritative. LangGraph 1.0 and CrewAI 1.9 verified. |
| Features | MEDIUM | 15 table-stakes features are well-defined and sourced. P2/P3 features are lower confidence — specifically the LangGraph `interrupt_before` HITL pattern needs API verification. |
| Architecture | MEDIUM | LangGraph StateGraph patterns are HIGH confidence (official docs). CrewAI agent-as-LangGraph-node pattern is MEDIUM (community sources, consistent across multiple articles). File-based Colab handoff is pragmatic and confirmed by multiple practitioners. |
| Pitfalls | MEDIUM | Most pitfalls have multiple independent sources. CrewAI hallucination bug (#3154) is a confirmed GitHub issue. Contrastive collapse patterns come from peer-reviewed contrastive learning literature. Colab timeout behavior is MEDIUM (community sources). |

**Overall confidence:** MEDIUM

### Gaps to Address

- **InfoNCE custom Trainer implementation:** The exact pattern for overriding `compute_loss` in a TRL Trainer subclass to implement InfoNCE with in-batch negatives is not from a single canonical source. This is the most novel technical component. Plan for iteration during Phase 2 — the smoke test (10 steps) is the empirical validation gate.

- **LangGraph 1.0 + CrewAI 1.9 state handoff API:** The community pattern (Crew.kickoff() → parse TaskOutput.raw → return state dict) needs verification against current API versions. TaskOutput schema may differ between CrewAI versions. Flag for Phase 4 research.

- **Optimal K for 20 Newsgroups with fine-tuned Mistral-7B embeddings:** Research on BERTopic and SimCSE finds K=20 (ground truth categories) is often not the K that maximizes silhouette — the actual recovered K will depend on how well contrastive fine-tuning separates the embedding space. Plan to report metrics across K=[10,15,20,25,30] rather than optimizing for a single K.

- **Colab idle timeout mitigation:** The 90-minute idle timer behavior for notebook execution (print statements do not reset it) is confirmed in community sources but not in official Google documentation. Test the checkpointing approach in a short test run before relying on it for the full 25-30 minute training run.

---

## Sources

### Primary (HIGH confidence)
- PyPI release pages for all pinned packages (verified 2026-03-03): torch 2.10.0, transformers 5.2.0, peft 0.18.1, bitsandbytes 0.49.2, accelerate 1.12.0, trl 0.29.0, langgraph 1.0.10, crewai 1.9.3, scikit-learn 1.8.0, umap-learn 0.5.11
- HuggingFace PEFT documentation — LoRA fine-tuning, BitsAndBytes 4-bit quantization
- LangGraph official docs (docs.langchain.com) — StateGraph API, TypedDict state schema, conditional edges
- CrewAI official docs (docs.crewai.com) — Agent/Task/Crew pattern, Pipeline concepts
- scikit-learn documentation — 20 Newsgroups dataset, KMeans, clustering metrics
- UMAP-learn documentation — UMAP for clustering
- E5 paper (arxiv:2401.00368) — LLM embedding extraction patterns (peer-reviewed)

### Secondary (MEDIUM confidence)
- kaitchup.substack.com — Mistral-7B QLoRA VRAM analysis on T4
- CrewAI GitHub issue #3154 — Agent hallucination bug (confirmed open issue)
- CrewAI GitHub issue #1258 — JSON output serialization bug
- LangGraph 1.0 release announcement (Medium, Oct 2025) — durable execution, checkpointing
- Multiple community articles on LangGraph + CrewAI hybrid architecture (consistent pattern across 3+ sources)
- Lil'Log — Contrastive Representation Learning (authoritative blog, peer-reviewed adjacent)
- arxiv:2403.15112 — Text Clustering with LLM Embeddings
- arxiv:2602.21806 — Empirical study of bugs in LLM agent frameworks
- Towards Data Science — t-SNE/UMAP visualization pitfalls
- Towards Data Science — K selection method comparison (silhouette vs ARI)

### Tertiary (LOW confidence)
- SoftMaxData blog — Agentic frameworks 2026 positioning (single source, confirms framework choices but not implementation details)
- LangGraph state management 2025 — sparkco.ai blog (unverified against official docs)

---

*Research completed: 2026-03-03*
*Ready for roadmap: yes*
