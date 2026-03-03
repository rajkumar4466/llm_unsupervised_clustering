# Feature Research

**Domain:** Agentic ML pipeline — unsupervised text clustering with LLM fine-tuning, LangGraph, and CrewAI
**Researched:** 2026-03-03
**Confidence:** MEDIUM (WebSearch verified against official docs and multiple credible sources; no single authoritative spec for this combination of technologies)

---

## Feature Landscape

### Table Stakes (Pipeline Doesn't Work Without These)

Features that must exist for the pipeline to produce its stated output. Missing any one of these = the system cannot run end-to-end.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| Data ingestion and corpus loading | No data = no pipeline; 20 Newsgroups is the default corpus | LOW | `sklearn.datasets.fetch_20newsgroups` handles this; headers/footers/quotes must be stripped to prevent trivial clustering on metadata rather than content |
| Text preprocessing (tokenization, truncation, cleaning) | LLMs require fixed-length token sequences; raw text cannot be fed directly to Mistral-7B | LOW | 128-token max enforced by T4 16GB VRAM constraint; truncation strategy matters — head truncation preserves topical signals better than tail truncation for newsgroup posts |
| Contrastive pair generation (document splitting) | Self-supervised InfoNCE loss requires positive pairs; no labels exist to define them | MEDIUM | Split each document at midpoint to create (anchor, positive) pairs; random crops are an alternative but midpoint split is simpler and well-validated for this objective |
| 4-bit quantized model loading (QLoRA/NF4) | Mistral-7B at full precision requires ~28GB VRAM; T4 has 16GB | MEDIUM | BitsAndBytesConfig with `load_in_4bit=True` and `bnb_4bit_quant_type="nf4"` is standard; requires `bitsandbytes` library; confidence: HIGH (official HuggingFace PEFT docs confirm) |
| LoRA adapter configuration and training | Contrastive learning requires updating embedding-relevant weights without full fine-tune cost | MEDIUM | r=16, alpha=32 targeting attention projection layers (q_proj, v_proj) is the standard starting point; PEFT library handles adapter injection; confidence: HIGH (official PEFT docs) |
| InfoNCE contrastive loss computation | This is the objective that teaches the model to cluster semantically related text together | MEDIUM | Temperature parameter (typically 0.07) is sensitive; in-batch negatives are standard; NT-Xent and SimCSE loss variants are alternatives |
| Embedding extraction via mean pooling | Clustering operates on fixed-size vectors, not token sequences | LOW | Mean-pool final hidden states over non-padding tokens; masking attention padding is required for correctness; EOS-token pooling is an alternative but mean pooling is more robust for this use case |
| K-Means clustering with optimal-K selection | Converts continuous embedding space into discrete topic assignments | MEDIUM | Silhouette analysis over K=2..30 range to find optimal K; elbow method alone is unreliable; scikit-learn KMeans with k-means++ initialization |
| Cluster quality evaluation (silhouette, ARI, NMI) | Without evaluation there is no signal that fine-tuning improved anything over the base model | LOW | Silhouette: internal metric (no labels needed); ARI and NMI: external metrics requiring held-out true labels; use held-out labels ONLY for evaluation, never for training |
| 2D visualization (t-SNE or UMAP) | Provides the primary human-interpretable output of clustering quality | MEDIUM | UMAP is faster and preserves global structure better for large datasets; t-SNE is better for local cluster separation; both should be run, colored by (a) discovered cluster and (b) true label |
| Top TF-IDF terms per cluster (topic interpretation) | Gives semantic meaning to cluster IDs; without this clusters are just numbered blobs | LOW | Aggregate all documents in a cluster into one pseudo-document, then rank by TF-IDF score; top-10 terms per cluster is standard |
| Base model vs fine-tuned model embedding comparison | The core learning claim: fine-tuning improves clustering quality | LOW | Run identical embedding extraction and clustering on base Mistral-7B (no LoRA); compare silhouette and ARI/NMI; this validates whether contrastive training did anything useful |
| Inference endpoint (embed + classify new text) | The pipeline must generalize beyond the training corpus to be useful | MEDIUM | Load fine-tuned model + saved cluster centroids; embed new document, find nearest centroid by cosine distance, return cluster ID + confidence score |
| CrewAI agent definitions per pipeline stage | Required by project constraints; each stage must be an agent with role/goal/backstory | MEDIUM | Six agents: DataPrepAgent, FineTuneAgent, EmbeddingAgent, ClusteringAgent, AnalysisAgent, InferenceAgent; each wraps a specific pipeline function as a tool |
| LangGraph state machine with typed state schema | Required by project constraints; controls workflow routing and holds intermediate artifacts | MEDIUM | TypedDict state schema passing data between nodes; conditional edges for routing on quality thresholds or errors; nodes correspond 1:1 with CrewAI agents |

---

### Differentiators (Learning/Research Value)

Features that are not required for basic operation but add significant value — either as learning objectives for this project or as improvements over a naive baseline.

| Feature | Value Proposition | Complexity | Notes |
|---------|-------------------|------------|-------|
| Conditional routing based on cluster quality | LangGraph can automatically re-trigger fine-tuning or adjust K if silhouette score is below threshold — demonstrates stateful agentic decision-making | HIGH | Edge condition: if silhouette < 0.25, route back to clustering with different K range; if silhouette < 0.15 after retry, route to fine-tuning rerun; this demonstrates real LangGraph value beyond linear pipelines |
| Side-by-side dual visualization (true vs discovered) | Direct visual comparison of how well discovered clusters map to actual newsgroup categories; makes the quality claim concrete | LOW | Two matplotlib subplots: left = UMAP colored by true label, right = UMAP colored by cluster assignment; Hungarian algorithm for optimal label-to-cluster assignment if computing visual accuracy |
| Per-cluster document count and purity analysis | Shows whether fine-tuned model produces balanced clusters or degenerates to one dominant cluster | LOW | Histogram of documents per cluster; cluster purity = fraction of most common true label within each cluster |
| Checkpoint-and-resume for LangGraph pipeline | T4 Colab sessions can be interrupted; LangGraph checkpointing allows resuming from the last successful node rather than restarting from scratch | MEDIUM | LangGraph MemorySaver or SQLiteSaver for checkpointing; saves model artifacts and intermediate embeddings to disk between nodes |
| Training loss curve and embedding drift tracking | Shows that contrastive learning actually changed the embedding geometry over epochs | LOW | Log InfoNCE loss per step; compute cosine similarity between base and fine-tuned embeddings for sample documents to show the fine-tuning effect |
| Multi-corpus pluggability | Design data ingestion to accept any HuggingFace dataset or local directory, not just 20 Newsgroups | MEDIUM | Abstract `DataIngestionAgent` tool to accept `dataset_name` and `text_column` parameters; makes the pipeline reusable beyond the demo corpus |
| Confidence score on inference predictions | Beyond just cluster assignment, return distance to centroid normalized into a [0,1] confidence score | LOW | Convert cosine distance to similarity; normalize across clusters; thresholds inform when to treat a prediction as "uncertain" |
| Human-in-the-loop checkpoint (HITL) | LangGraph supports interrupt-before patterns; inserting a pause after clustering lets a user inspect and approve cluster quality before inference endpoint is built | MEDIUM | Use LangGraph `interrupt_before` on the InferenceAgent node; requires resuming the graph with approval; demonstrates production-grade agentic patterns |

---

### Anti-Features (Deliberately Out of Scope)

Features that seem natural to add but should be explicitly avoided for this project.

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Real-time / streaming clustering | Feels like natural evolution; production systems need it | Requires online learning algorithms (Mini-Batch KMeans, streaming HDBSCAN) and continuous model updates; completely different architecture; scope explosion with no learning benefit | Stay batch; note streaming as future work |
| REST API / model serving endpoint | "Why can't I call this as an API?" is a natural question | Adds Docker, FastAPI, deployment config, and auth — none of which teach clustering or agentic orchestration; PROJECT.md explicitly out-of-scopes this | Document how to extend to serving as a post-project exercise |
| HDBSCAN or other density-based clustering | HDBSCAN doesn't require K upfront, which seems easier | With well-separated embedding clusters (which the fine-tuning should produce), K-Means is faster and simpler to evaluate with ARI/NMI; HDBSCAN assigns outliers (~74% on heterogeneous text per research) which complicates evaluation against true labels | Use K-Means; note HDBSCAN as alternative in analysis |
| Multiple LLM architecture comparison | "But what if LLaMA does better?" | PROJECT.md explicitly out-of-scopes this; running two 7B models doubles GPU time and Colab quota usage; the learning objective is the pipeline, not a benchmark | Document the architecture comparison as a potential extension |
| Supervised fine-tuning as fallback | "What if self-supervised doesn't work well?" | Using true labels in fine-tuning invalidates the unsupervised claim and changes the research question entirely; ARI/NMI would no longer be independent evaluation | Use held-out labels strictly for evaluation; never in the training loop |
| Web UI / dashboard | Visualization is more interactive and shareable as a dashboard | Matplotlib side-by-side plots in a Colab notebook achieve the same learning goal; a full dashboard (Streamlit, Gradio) adds a separate technology layer with no ML learning value | Notebook plots are sufficient; note dashboard as future extension |
| Automatic hyperparameter tuning (Optuna/Ray Tune) | Seems like best practice for production ML | With only ~3K training samples and 2 epochs possible on T4, there is not enough budget for HPO sweeps; premature optimization before validating the core pipeline works | Fix hyperparameters at sensible defaults; document sensitivity analysis as future work |
| Full Colab-to-local artifact sync via APIs | "The pipeline should move data automatically" | Adds credential management, Drive APIs, or tunneling complexity; the learning objective is ML + agents, not MLOps infrastructure | Use explicit save/load cells in notebooks with clear naming conventions; manual but transparent |

---

## Feature Dependencies

```
[Data Ingestion + Preprocessing]
    └──requires──> [Contrastive Pair Generation]
                       └──requires──> [LoRA Fine-Tuning (InfoNCE)]
                                          └──requires──> [Embedding Extraction (Mean Pool)]
                                                             └──requires──> [K-Means + Optimal-K]
                                                                                ├──requires──> [Cluster Evaluation (Silhouette, ARI, NMI)]
                                                                                ├──requires──> [UMAP/t-SNE Visualization]
                                                                                ├──requires──> [TF-IDF Top Terms per Cluster]
                                                                                └──requires──> [Inference Endpoint (Embed + Classify)]

[4-bit Quantization (QLoRA/NF4)]
    └──required-by──> [LoRA Fine-Tuning]  (without quantization, 7B model OOMs on T4)

[Base Model Embedding Extraction]
    └──enhances──> [Cluster Evaluation]  (comparison baseline requires running embedding extraction twice)

[LangGraph State Schema]
    └──wraps──> [All pipeline stages as graph nodes]

[CrewAI Agent Definitions]
    └──wraps──> [All pipeline stages as agent tasks]
    └──runs-inside──> [LangGraph nodes]

[Conditional Routing]
    └──requires──> [Cluster Evaluation]  (routing logic reads silhouette score from state)
    └──requires──> [LangGraph State Machine]

[Checkpoint-and-Resume]
    └──requires──> [LangGraph State Machine]

[Inference Endpoint]
    └──requires──> [K-Means Centroids saved to disk]
    └──requires──> [Fine-tuned LoRA adapters saved to disk]
```

### Dependency Notes

- **Contrastive Pair Generation requires Data Preprocessing:** Pairs are constructed from cleaned, tokenized documents; raw text produces noisy pairs.
- **LoRA Fine-Tuning requires 4-bit Quantization:** On T4 (16GB), Mistral-7B at 4-bit is ~4-5GB; the remaining VRAM is needed for activations, gradients, and LoRA parameter updates.
- **Cluster Evaluation requires held-out true labels (ARI/NMI):** True labels from 20 Newsgroups are used ONLY here — never earlier in the pipeline. The silhouette score is the primary internal metric during development because it works without labels.
- **Inference Endpoint requires saved artifacts:** The inference path runs outside of training; centroids and LoRA adapters must be persisted to disk (HuggingFace save_pretrained + numpy centroid array) before the inference node runs.
- **CrewAI runs inside LangGraph nodes:** LangGraph handles state, routing, and checkpointing. CrewAI agents are the workers inside each node. They do not conflict but the interaction pattern needs explicit design — the agent's task result must be parsed and written back to LangGraph state.

---

## MVP Definition

### Launch With (v1) — Core Pipeline End-to-End

Minimum set needed to validate that contrastive fine-tuning + LangGraph + CrewAI produces better clusters than a baseline. All 15 table-stakes features are required.

- [ ] Data ingestion + preprocessing — without this there is no input
- [ ] Contrastive pair generation — the self-supervised training signal
- [ ] 4-bit quantized Mistral-7B loading — required to fit on T4
- [ ] LoRA adapter training with InfoNCE loss — the core learning objective
- [ ] Mean-pooled embedding extraction — converts model outputs to cluster-able vectors
- [ ] K-Means with silhouette-based optimal-K — produces cluster assignments
- [ ] ARI + NMI evaluation against true labels — validates that fine-tuning improved quality
- [ ] t-SNE / UMAP side-by-side visualization — human-interpretable output
- [ ] TF-IDF top terms per cluster — gives semantic meaning to results
- [ ] Base model vs fine-tuned model comparison — proves the contrastive learning was worth it
- [ ] Inference on new documents — end-to-end pipeline validation
- [ ] CrewAI agent definitions for each stage — satisfies framework learning objective
- [ ] LangGraph linear state machine connecting all agents — satisfies framework learning objective

### Add After Core Pipeline Works (v1.x)

- [ ] Conditional LangGraph routing on silhouette threshold — once the linear pipeline works, add the quality-gating edge; this is where LangGraph's graph semantics show their value over a simple function chain
- [ ] Checkpoint-and-resume — add after the first Colab session gets interrupted (pragmatic trigger)
- [ ] Per-cluster purity and document count histogram — low effort, adds interpretive depth
- [ ] Training loss curve and embedding drift tracking — low effort, strengthens the "fine-tuning worked" claim

### Future Consideration (v2+)

- [ ] Human-in-the-loop checkpoint (HITL) — high complexity relative to learning value; worth adding if the project becomes a demo for others
- [ ] Multi-corpus pluggability — reasonable refactor once the pipeline is proven on 20 Newsgroups
- [ ] Confidence scores on inference — minor addition once inference is working

---

## Feature Prioritization Matrix

| Feature | Learning/Research Value | Implementation Cost | Priority |
|---------|------------------------|---------------------|----------|
| Data ingestion + preprocessing | HIGH | LOW | P1 |
| Contrastive pair generation | HIGH | LOW | P1 |
| 4-bit quantization + LoRA training | HIGH | MEDIUM | P1 |
| Embedding extraction (mean pool) | HIGH | LOW | P1 |
| K-Means + optimal-K selection | HIGH | MEDIUM | P1 |
| Cluster evaluation (silhouette, ARI, NMI) | HIGH | LOW | P1 |
| UMAP/t-SNE dual visualization | HIGH | MEDIUM | P1 |
| TF-IDF top terms per cluster | HIGH | LOW | P1 |
| Base vs fine-tuned comparison | HIGH | LOW | P1 |
| Inference endpoint | HIGH | MEDIUM | P1 |
| CrewAI agent definitions | HIGH (framework objective) | MEDIUM | P1 |
| LangGraph state machine (linear) | HIGH (framework objective) | MEDIUM | P1 |
| Conditional routing on quality threshold | HIGH | HIGH | P2 |
| Checkpoint-and-resume | MEDIUM | MEDIUM | P2 |
| Per-cluster purity analysis | MEDIUM | LOW | P2 |
| Training loss curve tracking | MEDIUM | LOW | P2 |
| Human-in-the-loop checkpoint | MEDIUM | HIGH | P3 |
| Multi-corpus pluggability | LOW | MEDIUM | P3 |
| Confidence scores on inference | LOW | LOW | P3 |

**Priority key:**
- P1: Required for end-to-end pipeline to validate the core learning claim
- P2: Adds meaningful depth once P1 is working; add iteratively
- P3: Nice to have; defer until P1 and P2 are solid

---

## Competitor / Reference Implementation Analysis

This is a research/learning project, not a product. The relevant "competitors" are reference implementations and related tools.

| Feature | BERTopic | SimCSE / E5 | Naive TF-IDF + KMeans | This Project's Approach |
|---------|----------|-------------|----------------------|------------------------|
| Embedding model | Sentence-BERT (frozen) | Dedicated embedding model | No embeddings; bag-of-words | Mistral-7B fine-tuned with contrastive loss |
| Clustering algorithm | HDBSCAN (density-based) | KMeans | KMeans | KMeans with silhouette-based K selection |
| Dimensionality reduction | UMAP (built-in) | None needed | TruncatedSVD/LSA | UMAP for visualization only (not pre-clustering reduction) |
| Topic interpretation | c-TF-IDF (class-based) | None | Standard TF-IDF | Standard TF-IDF per cluster |
| Agent orchestration | None | None | None | LangGraph + CrewAI |
| Fine-tuning for clustering | None — uses pretrained | Yes (supervised contrastive) | None | Self-supervised (unsupervised) contrastive |
| GPU required | No (sentence-transformers are small) | Yes | No | Yes (T4 via Colab) |

**Key differentiation:** The project combines (a) fine-tuning a generative LLM specifically for clustering via self-supervised contrastive learning with (b) agentic orchestration via LangGraph + CrewAI. Neither BERTopic nor SimCSE does both. The learning value is in the integration, not in out-performing BERTopic.

---

## Sources

- [BERTopic documentation — pipeline components and c-TF-IDF](https://maartengr.github.io/BERTopic/getting_started/clustering/clustering.html) — MEDIUM confidence
- [HuggingFace PEFT documentation — LoRA fine-tuning](https://huggingface.co/blog/peft) — HIGH confidence
- [Databricks — Efficient fine-tuning with LoRA guide](https://www.databricks.com/blog/efficient-fine-tuning-lora-guide-llms) — MEDIUM confidence
- [scikit-learn — Clustering text documents with K-Means](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html) — HIGH confidence
- [intfloat/e5-mistral-7b-instruct — Mistral-7B embedding extraction patterns](https://huggingface.co/intfloat/e5-mistral-7b-instruct) — MEDIUM confidence
- [LangGraph state management 2025](https://sparkco.ai/blog/mastering-langgraph-state-management-in-2025) — LOW confidence (blog, not official docs)
- [CrewAI Pipelines documentation](https://docs.crewai.com/core-concepts/Pipeline/) — MEDIUM confidence
- [Text Clustering for Topic Identification: TF-IDF and K-Means on 20 Newsgroups](https://easychair.org/publications/preprint/C6Ft) — MEDIUM confidence
- [Clustering evaluation metrics — silhouette, ARI, NMI](https://www.geeksforgeeks.org/machine-learning/clustering-metrics/) — MEDIUM confidence
- [UMAP for clustering documentation](https://umap-learn.readthedocs.io/en/latest/clustering.html) — HIGH confidence
- [DataCamp — CrewAI vs LangGraph vs AutoGen comparison](https://www.datacamp.com/tutorial/crewai-vs-langgraph-vs-autogen) — MEDIUM confidence
- [Improving text embeddings with large language models (E5 paper)](https://arxiv.org/pdf/2401.00368) — HIGH confidence (peer-reviewed)

---

*Feature research for: Unsupervised text clustering with LLM fine-tuning, LangGraph, and CrewAI*
*Researched: 2026-03-03*
