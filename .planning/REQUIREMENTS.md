# Requirements: Unsupervised Text Clustering with LLM Fine-Tuning

**Defined:** 2026-03-03
**Core Value:** Given any collection of unlabeled text, automatically discover meaningful topic groups and classify new documents — with measurably better quality than baseline embeddings.

## v1 Requirements

### Data Pipeline

- [x] **DATA-01**: System can load 20 Newsgroups dataset with headers, footers, and quotes stripped to prevent metadata leakage
- [x] **DATA-02**: System can clean and filter texts (normalize whitespace, filter documents <20 words, truncate to 256 words)
- [x] **DATA-03**: System can generate contrastive pairs by splitting each document at midpoint into (anchor, positive) halves
- [x] **DATA-04**: System holds out true labels for evaluation only — never used in training
- [ ] **DATA-05**: System pushes preprocessed dataset to HuggingFace Hub so Colab notebooks can load_dataset() directly without manual file transfer

### Model Fine-Tuning

- [ ] **TUNE-01**: System can load Mistral-7B with 4-bit NF4 quantization via BitsAndBytes to fit T4 16GB VRAM
- [ ] **TUNE-02**: System can apply LoRA adapters (r=16, alpha=32) targeting q_proj, v_proj, k_proj, o_proj layers
- [ ] **TUNE-03**: System can train with InfoNCE contrastive loss on document-half pairs (temperature=0.07)
- [ ] **TUNE-04**: System can fine-tune on ~3K samples for 2 epochs within 30 minutes on T4 GPU
- [ ] **TUNE-05**: System saves LoRA adapter weights and training artifacts to disk/Drive after training

### Embedding

- [x] **EMBED-01**: System can extract embeddings from fine-tuned model via mean-pooled last hidden states with attention masking
- [x] **EMBED-02**: System can extract embeddings from base model (LoRA disabled) for comparison baseline
- [x] **EMBED-03**: System can L2-normalize all embeddings for cosine-compatible clustering
- [x] **EMBED-04**: System saves embeddings as numpy arrays to disk for downstream consumption

### Clustering

- [x] **CLUST-01**: System can run K-Means clustering on embeddings with k-means++ initialization
- [x] **CLUST-02**: System can determine optimal K via silhouette score sweep over K=5..30 range
- [x] **CLUST-03**: System can evaluate cluster quality with silhouette score (internal), ARI and NMI (external, using held-out true labels)
- [x] **CLUST-04**: System can compare fine-tuned vs base model clustering metrics in a summary table
- [x] **CLUST-05**: System saves K-Means model (centroids) to disk for inference

### Analysis & Visualization

- [x] **VIS-01**: System can generate UMAP 2D projections of embeddings
- [x] **VIS-02**: System can generate t-SNE 2D projections of embeddings
- [x] **VIS-03**: System can produce side-by-side plots: discovered clusters vs true labels for both UMAP and t-SNE
- [x] **VIS-04**: System can extract and display top-10 TF-IDF terms per cluster for topic interpretation
- [x] **VIS-05**: System can plot training loss curve over steps
- [x] **VIS-06**: System can display per-cluster document count histogram and purity analysis

### Inference

- [ ] **INFER-01**: System can embed new text using fine-tuned model and assign to nearest cluster centroid
- [ ] **INFER-02**: System can return confidence score based on distance to assigned centroid
- [ ] **INFER-03**: System can classify multiple example texts and display results with cluster IDs

### Agent Orchestration

- [ ] **AGENT-01**: CrewAI DataPrepAgent handles data loading, preprocessing, and contrastive pair generation
- [ ] **AGENT-02**: CrewAI FineTuneAgent manages model loading, LoRA setup, and contrastive training
- [ ] **AGENT-03**: CrewAI EmbeddingAgent extracts embeddings from both base and fine-tuned models
- [x] **AGENT-04**: CrewAI ClusteringAgent runs K-Means, optimal-K selection, and evaluation
- [x] **AGENT-05**: CrewAI AnalysisAgent produces visualizations and topic interpretation
- [ ] **AGENT-06**: CrewAI InferenceAgent handles new document classification

### Workflow Orchestration

- [x] **ORCH-01**: LangGraph StateGraph defines typed state schema (PipelineState TypedDict) holding paths to all artifacts
- [x] **ORCH-02**: LangGraph nodes wrap each CrewAI agent, parsing task results back into state
- [ ] **ORCH-03**: LangGraph conditional edge routes back to clustering if silhouette score < threshold
- [ ] **ORCH-04**: LangGraph pipeline runs end-to-end from data prep through inference
- [ ] **ORCH-05**: LangGraph checkpoint-and-resume allows restarting from last successful node after interruption

## v2 Requirements

### Extended Orchestration

- **ORCH-06**: Human-in-the-loop pause after clustering for manual inspection before inference
- **ORCH-07**: LangGraph conditional routing back to fine-tuning if clustering quality remains poor after K adjustment

### Extended Data

- **DATA-06**: System accepts any HuggingFace dataset or local text directory (multi-corpus pluggability)
- **DATA-07**: System can compare clustering results across multiple datasets

### Extended Analysis

- **VIS-07**: Embedding drift tracking showing how fine-tuning changed embedding geometry
- **INFER-04**: Confidence thresholds with "uncertain" classification for low-confidence predictions

## Out of Scope

| Feature | Reason |
|---------|--------|
| Real-time / streaming clustering | Requires online learning algorithms; completely different architecture |
| REST API / model serving | Adds Docker, FastAPI, deployment — not the learning objective |
| Multiple LLM architectures (LLaMA, etc.) | Doubles GPU time; pipeline learning is the goal, not benchmarking |
| Supervised fine-tuning | Invalidates the unsupervised claim |
| HDBSCAN clustering | Assigns ~74% as outliers on heterogeneous text; K-Means is simpler for evaluation |
| Web UI / dashboard | Notebook plots are sufficient for learning |
| Hyperparameter tuning (Optuna/Ray) | Not enough training budget on T4 for HPO sweeps |
| Automated Colab-to-local sync via APIs | Adds credential/Drive API complexity; manual save/load is transparent |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Phase 1 | Complete |
| DATA-02 | Phase 1 | Complete |
| DATA-03 | Phase 1 | Complete |
| DATA-04 | Phase 1 | Complete |
| DATA-05 | Phase 1 | Pending |
| AGENT-01 | Phase 1 | Pending |
| ORCH-01 | Phase 1 | Complete (01-01) |
| ORCH-02 | Phase 1 | Complete (01-01) |
| TUNE-01 | Phase 2 | Pending |
| TUNE-02 | Phase 2 | Pending |
| TUNE-03 | Phase 2 | Pending |
| TUNE-04 | Phase 2 | Pending |
| TUNE-05 | Phase 2 | Pending |
| EMBED-01 | Phase 2 | Complete |
| EMBED-02 | Phase 2 | Complete |
| EMBED-03 | Phase 2 | Complete |
| EMBED-04 | Phase 2 | Complete |
| AGENT-02 | Phase 2 | Pending |
| AGENT-03 | Phase 2 | Pending |
| CLUST-01 | Phase 3 | Complete |
| CLUST-02 | Phase 3 | Complete |
| CLUST-03 | Phase 3 | Complete |
| CLUST-04 | Phase 3 | Complete (03-03) |
| CLUST-05 | Phase 3 | Complete |
| VIS-01 | Phase 3 | Complete |
| VIS-02 | Phase 3 | Complete |
| VIS-03 | Phase 3 | Complete |
| VIS-04 | Phase 3 | Complete (03-03) |
| VIS-05 | Phase 3 | Complete |
| VIS-06 | Phase 3 | Complete |
| AGENT-04 | Phase 3 | Complete |
| AGENT-05 | Phase 3 | Complete |
| INFER-01 | Phase 4 | Pending |
| INFER-02 | Phase 4 | Pending |
| INFER-03 | Phase 4 | Pending |
| AGENT-06 | Phase 4 | Pending |
| ORCH-03 | Phase 4 | Pending |
| ORCH-04 | Phase 4 | Pending |
| ORCH-05 | Phase 4 | Pending |

**Coverage:**
- v1 requirements: 39 total
- Mapped to phases: 39
- Unmapped: 0

---
*Requirements defined: 2026-03-03*
*Last updated: 2026-03-03 after roadmap revision — added DATA-05 (HF Hub push); restructured from 6 phases to 4 with agents built from Phase 1*
