# Roadmap: Unsupervised Text Clustering with LLM Fine-Tuning

## Overview

Four phases deliver an end-to-end agentic ML pipeline where agents are built from the start — not retrofitted afterward. Phase 1 plants the LangGraph StateGraph and DataPrepAgent at the foundation, pushing clean data to HuggingFace Hub so every downstream phase can load_dataset() directly. Phase 2 runs GPU-intensive fine-tuning and embedding extraction on Colab through FineTuneAgent and EmbeddingAgent as LangGraph nodes. Phase 3 adds ClusteringAgent and AnalysisAgent for local clustering, visualization, and base-vs-fine-tuned comparison. Phase 4 completes the pipeline with InferenceAgent, conditional routing on silhouette threshold, and checkpoint-resume capability.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [ ] **Phase 1: Foundation + Data Agent** - LangGraph StateGraph, DataPrepAgent, clean corpus, and preprocessed dataset pushed to HuggingFace Hub
- [ ] **Phase 2: Fine-Tuning + Embedding Agent (Colab)** - FineTuneAgent and EmbeddingAgent as LangGraph nodes; trained LoRA adapter and embeddings saved via Colab T4
- [x] **Phase 3: Clustering + Analysis Agent** - ClusteringAgent and AnalysisAgent as LangGraph nodes; optimal-K clustering, visualizations, and base-vs-fine-tuned comparison (completed 2026-03-03)
- [ ] **Phase 4: Inference + Advanced Orchestration** - InferenceAgent, conditional routing, checkpoint-resume, and full end-to-end pipeline validation

## Phase Details

### Phase 1: Foundation + Data Agent
**Goal**: The LangGraph StateGraph and DataPrepAgent are wired and verified; the clean corpus is pushed to HuggingFace Hub so any phase can load_dataset() directly
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04, DATA-05, AGENT-01, ORCH-01, ORCH-02
**Success Criteria** (what must be TRUE):
  1. LangGraph PipelineState TypedDict schema compiles with all artifact path fields; instantiating the StateGraph with DataPrepAgent as first node runs without error
  2. 20 Newsgroups loads with headers, footers, and quotes stripped; printing 5 documents shows no group/author metadata
  3. Filtered corpus contains only documents >= 20 words, truncated to 256 words; contrastive pairs (anchor, positive) are generated from document midpoint splits
  4. True labels are held in a separate file never touched by training code
  5. Preprocessed dataset is pushed to HuggingFace Hub and `load_dataset("<repo>")` in a fresh Colab session returns the correct split with correct columns
**Plans:** 2/3 plans executed
Plans:
- [x] 01-01-PLAN.md — PipelineState TypedDict, StateGraph scaffold, config, requirements
- [ ] 01-02-PLAN.md — Data preprocessing tools (load, filter, pairs, labels) with tests
- [ ] 01-03-PLAN.md — CrewAI DataPrepAgent, HF Hub push, main.py entry point

### Phase 2: Fine-Tuning + Embedding Agent (Colab)
**Goal**: FineTuneAgent and EmbeddingAgent run as LangGraph nodes; Mistral-7B is contrastively fine-tuned on T4 and base + fine-tuned embeddings are saved for downstream phases
**Depends on**: Phase 1
**Requirements**: TUNE-01, TUNE-02, TUNE-03, TUNE-04, TUNE-05, EMBED-01, EMBED-02, EMBED-03, EMBED-04, AGENT-02, AGENT-03
**Success Criteria** (what must be TRUE):
  1. FineTuneAgent and EmbeddingAgent have corresponding LangGraph nodes that validate expected output artifacts exist on disk before marking the node complete
  2. Colab notebook loads dataset via `load_dataset()` from HuggingFace Hub; Mistral-7B loads with 4-bit NF4 quantization and LoRA adapters (r=16, alpha=32) without OOM crash; a 10-step smoke test completes
  3. Full contrastive training runs on ~3K samples for 2 epochs in under 30 minutes on T4; training loss decreases and embedding variance stays above 0.01
  4. LoRA adapter weights and training loss curve are saved to Google Drive and HuggingFace after training completes
  5. Fine-tuned embeddings (mean-pooled, L2-normalized) and base model embeddings are each saved as .npy files to Drive and readable by the local orchestrator
**Plans:** 3/4 plans executed
Plans:
- [ ] 02-01-PLAN.md — Embedding utilities and Colab fine-tuning notebook (InfoNCE Trainer, QLoRA, smoke test)
- [ ] 02-02-PLAN.md — Colab embedding extraction notebook (base + fine-tuned via disable_adapter)
- [ ] 02-03-PLAN.md — PipelineState Phase 2 fields, CrewAI FineTuneAgent and EmbeddingAgent definitions
- [ ] 02-04-PLAN.md — LangGraph node wrappers and Phase 2 integration checkpoint

### Phase 3: Clustering + Analysis Agent
**Goal**: ClusteringAgent and AnalysisAgent run as LangGraph nodes; embeddings are clustered at optimal K and the base-vs-fine-tuned quality comparison is produced
**Depends on**: Phase 2
**Requirements**: CLUST-01, CLUST-02, CLUST-03, CLUST-04, CLUST-05, VIS-01, VIS-02, VIS-03, VIS-04, VIS-05, VIS-06, AGENT-04, AGENT-05
**Success Criteria** (what must be TRUE):
  1. ClusteringAgent and AnalysisAgent have corresponding LangGraph nodes; running the graph through Phase 3 populates all state fields without KeyError
  2. K-Means runs across K=5..30 and optimal K is selected using a silhouette + elbow + ARI sweep; the chosen K is reported alongside the metric table
  3. Silhouette score, ARI, and NMI against held-out true labels are computed and displayed for both fine-tuned and base model embeddings in a single comparison table
  4. UMAP and t-SNE 2D projections are generated; side-by-side plots show discovered clusters vs. true labels for both projection methods
  5. Top-10 TF-IDF terms per cluster are displayed; training loss curve is plotted; per-cluster document count and purity histogram is shown
**Plans:** 4/4 plans complete
Plans:
- [x] 03-01-PLAN.md — Clustering toolkit: K-sweep, metrics, model persistence, TF-IDF topic extraction
- [x] 03-02-PLAN.md — Visualization toolkit: UMAP/t-SNE projections, side-by-side plots, loss curve, histogram
- [x] 03-03-PLAN.md — Comparison pipeline: base vs fine-tuned orchestration, metrics table, full analysis workflow
- [ ] 03-04-PLAN.md — CrewAI agents (ClusteringAgent, AnalysisAgent) and LangGraph node wrappers

### Phase 4: Inference + Advanced Orchestration
**Goal**: InferenceAgent classifies new documents; LangGraph conditional routing and checkpoint-resume are functional; the full end-to-end pipeline is validated
**Depends on**: Phase 3
**Requirements**: INFER-01, INFER-02, INFER-03, AGENT-06, ORCH-03, ORCH-04, ORCH-05
**Success Criteria** (what must be TRUE):
  1. InferenceAgent has a corresponding LangGraph node; given a new text string the node embeds it using the fine-tuned LoRA model, finds the nearest centroid, and returns a cluster ID with confidence score
  2. Multiple example texts from different 20 Newsgroups categories (including out-of-sample docs) are classified and results show cluster ID, top TF-IDF terms for that cluster, and confidence score
  3. A LangGraph conditional edge checks silhouette score after clustering; if the score is below threshold the graph routes back to the clustering node with adjusted K rather than proceeding to analysis
  4. LangGraph checkpoint-and-resume is functional: killing the process mid-pipeline and restarting resumes from the last successfully completed node without re-running earlier stages
  5. The full pipeline runs end-to-end from raw 20 Newsgroups data through inference, producing cluster metrics consistent with Phase 3 standalone execution
**Plans**: TBD

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation + Data Agent | 2/3 | In Progress|  |
| 2. Fine-Tuning + Embedding Agent (Colab) | 3/4 | In Progress|  |
| 3. Clustering + Analysis Agent | 4/4 | Complete   | 2026-03-03 |
| 4. Inference + Advanced Orchestration | 0/TBD | Not started | - |
