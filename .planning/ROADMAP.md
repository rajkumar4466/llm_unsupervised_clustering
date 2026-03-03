# Roadmap: Unsupervised Text Clustering with LLM Fine-Tuning

## Overview

Six phases deliver an end-to-end agentic ML pipeline: starting with data quality gates that prevent trivial clustering, moving through GPU-intensive fine-tuning and embedding extraction on Colab, then local clustering and visualization, followed by LangGraph + CrewAI orchestration wired around proven components, an inference endpoint that validates the full pipeline claim, and finally advanced orchestration features (conditional routing, checkpointing) that demonstrate LangGraph's real value beyond a linear chain.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [ ] **Phase 1: Data Preparation and Environment Setup** - Clean corpus, verified environment, contrastive pairs ready for training
- [ ] **Phase 2: Fine-Tuning and Embedding Extraction** - Trained LoRA adapter and embeddings saved to Drive via Colab T4
- [ ] **Phase 3: Clustering and Evaluation** - Optimal-K clusters, evaluation metrics, and visualizations from embeddings
- [ ] **Phase 4: Agent Orchestration Integration** - LangGraph + CrewAI pipeline wiring all stages end-to-end
- [ ] **Phase 5: Inference Endpoint** - New documents classified to discovered clusters with confidence scores
- [ ] **Phase 6: Advanced Orchestration** - Conditional routing, checkpoint-resume, and deeper analysis features

## Phase Details

### Phase 1: Data Preparation and Environment Setup
**Goal**: The corpus is clean, metadata-free, and paired for contrastive training; the environment is reproducible and verified
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04
**Success Criteria** (what must be TRUE):
  1. 20 Newsgroups loads with headers, footers, and quotes stripped; printing 5 documents shows no group/author metadata
  2. Filtered corpus contains only documents >= 20 words, truncated to 256 words, with normalized whitespace
  3. Contrastive pair dataset exists: each document split at midpoint into (anchor, positive) halves, saved to disk
  4. True labels are held in a separate file never touched by training code (verified by inspecting training dataloader)
  5. All pinned dependencies install without conflict and a smoke-test import of torch, transformers, peft, bitsandbytes, crewai, and langgraph succeeds
**Plans**: TBD

### Phase 2: Fine-Tuning and Embedding Extraction
**Goal**: Mistral-7B is contrastively fine-tuned on T4 within budget; base and fine-tuned embeddings are saved for local consumption
**Depends on**: Phase 1
**Requirements**: TUNE-01, TUNE-02, TUNE-03, TUNE-04, TUNE-05, EMBED-01, EMBED-02, EMBED-03, EMBED-04
**Success Criteria** (what must be TRUE):
  1. Mistral-7B loads in Colab with 4-bit NF4 quantization and LoRA adapters (r=16, alpha=32) without OOM crash; a 10-step smoke test completes
  2. Full contrastive training runs on ~3K samples for 2 epochs in under 30 minutes on T4; training loss decreases and embedding variance stays above 0.01
  3. LoRA adapter weights and training loss curve are saved to Google Drive after training completes
  4. Fine-tuned embeddings (mean-pooled, L2-normalized) and base model embeddings are each saved as .npy files to Drive and readable locally
**Plans**: TBD

### Phase 3: Clustering and Evaluation
**Goal**: Embeddings are clustered at optimal K; quality is measured and visualized with full base-vs-fine-tuned comparison
**Depends on**: Phase 2
**Requirements**: CLUST-01, CLUST-02, CLUST-03, CLUST-04, CLUST-05, VIS-01, VIS-02, VIS-03, VIS-04, VIS-05, VIS-06
**Success Criteria** (what must be TRUE):
  1. K-Means runs across K=5..30 and optimal K is selected using a silhouette + elbow + ARI sweep; the chosen K is reported alongside the metric table
  2. Silhouette score, ARI, and NMI against held-out true labels are computed and displayed for both fine-tuned and base model embeddings in a single comparison table
  3. UMAP and t-SNE 2D projections are generated; side-by-side plots show discovered clusters vs. true labels for both projection methods
  4. Top-10 TF-IDF terms per cluster are displayed for semantic interpretation; training loss curve is plotted; per-cluster document count and purity histogram is shown
  5. K-Means centroids are saved to disk as a .pkl file usable by inference
**Plans**: TBD

### Phase 4: Agent Orchestration Integration
**Goal**: LangGraph StateGraph connects all six CrewAI agents through a verified linear pipeline with file-based Colab handoffs and artifact validation at each node
**Depends on**: Phase 3
**Requirements**: AGENT-01, AGENT-02, AGENT-03, AGENT-04, AGENT-05, AGENT-06, ORCH-01, ORCH-02, ORCH-04
**Success Criteria** (what must be TRUE):
  1. PipelineState TypedDict schema defines all inter-node artifact paths; running the graph from data prep through analysis populates every state field without KeyError
  2. Each CrewAI agent (DataPrep, FineTune, Embedding, Cluster, Analysis, Inference) has a corresponding LangGraph node that validates the expected output artifact exists on disk before marking the node complete
  3. The Colab handoff nodes write sentinel files and poll for completion sentinels; an agent that "finishes" in under 5 seconds is detected as a hallucination and raises an error
  4. The full pipeline runs end-to-end producing the same cluster metrics as Phase 3 standalone execution
**Plans**: TBD

### Phase 5: Inference Endpoint
**Goal**: New documents are embedded and assigned to a discovered cluster; the pipeline claim — that novel text can be classified — is validated on out-of-sample documents
**Depends on**: Phase 4
**Requirements**: INFER-01, INFER-02, INFER-03
**Success Criteria** (what must be TRUE):
  1. Given a new text string, the inference function embeds it using the fine-tuned LoRA model, finds the nearest centroid, and returns a cluster ID
  2. A confidence score (distance to assigned centroid) is returned alongside the cluster ID for each classification
  3. Multiple example texts from different 20 Newsgroups categories (including out-of-sample docs) are classified and results are displayed showing cluster ID, top TF-IDF terms for that cluster, and confidence score
**Plans**: TBD

### Phase 6: Advanced Orchestration
**Goal**: The linear pipeline gains conditional routing on quality threshold and checkpoint-resume capability; deeper interpretive analysis is added
**Depends on**: Phase 5
**Requirements**: ORCH-03, ORCH-05
**Success Criteria** (what must be TRUE):
  1. A LangGraph conditional edge checks silhouette score after clustering; if the score is below threshold the graph routes back to the clustering node with adjusted K rather than proceeding to analysis
  2. LangGraph checkpoint-and-resume is functional: killing the process mid-pipeline and restarting it resumes from the last successfully completed node without re-running earlier stages
**Plans**: TBD

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4 → 5 → 6

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Data Preparation and Environment Setup | 0/TBD | Not started | - |
| 2. Fine-Tuning and Embedding Extraction | 0/TBD | Not started | - |
| 3. Clustering and Evaluation | 0/TBD | Not started | - |
| 4. Agent Orchestration Integration | 0/TBD | Not started | - |
| 5. Inference Endpoint | 0/TBD | Not started | - |
| 6. Advanced Orchestration | 0/TBD | Not started | - |
