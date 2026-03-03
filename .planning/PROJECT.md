# Unsupervised Text Clustering with LLM Fine-Tuning

## What This Is

An agentic pipeline that fine-tunes a large language model (Mistral-7B) using self-supervised contrastive learning to discover topics in unlabeled text documents. The system is orchestrated by CrewAI agents connected via a LangGraph state machine, producing clusters, visualizations, and an inference endpoint — all without human-labeled data.

## Core Value

Given any collection of unlabeled text, automatically discover meaningful topic groups and classify new documents into those groups — with better quality than baseline embeddings.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Load and preprocess text data (20 Newsgroups as default, pluggable for other corpora)
- [ ] Fine-tune Mistral-7B with LoRA using self-supervised contrastive learning (no labels)
- [ ] Extract embeddings from fine-tuned model via mean-pooled hidden states
- [ ] Cluster embeddings using K-Means with automatic optimal-K selection
- [ ] Evaluate cluster quality (silhouette score, ARI, NMI against held-out true labels)
- [ ] Visualize clusters with t-SNE and UMAP (discovered vs true labels side-by-side)
- [ ] Analyze discovered clusters — extract top TF-IDF terms per cluster
- [ ] Compare fine-tuned model embeddings vs base model embeddings
- [ ] Inference pipeline — embed new text and assign to discovered cluster with confidence
- [ ] CrewAI agents for each pipeline stage (data prep, fine-tuning, embedding, clustering, analysis, inference)
- [ ] LangGraph state machine controlling the workflow graph with conditional routing
- [ ] GPU-intensive work runs in Google Colab notebooks; local code handles orchestration

### Out of Scope

- Real-time streaming clustering — batch processing only
- Model serving / API deployment — focus is on the pipeline, not production serving
- Multiple LLM architectures comparison — stick with Mistral-7B
- Supervised fine-tuning — this is strictly unsupervised/self-supervised

## Context

- **Dataset:** 20 Newsgroups (20 categories, ~18K documents). Headers/footers/quotes stripped to avoid trivial clustering. True labels held out for evaluation only.
- **Model:** Mistral-7B-v0.1 with 4-bit quantization (NF4) + LoRA adapters (r=16, alpha=32) targeting attention projection layers.
- **Self-supervised objective:** Contrastive learning (InfoNCE loss) — split each document in half, train model to pull halves together in embedding space.
- **Frameworks:** CrewAI for agent definitions, LangGraph for workflow state machine, HuggingFace Transformers + PEFT + BitsAndBytes for model handling.
- **Runtime:** Google Colab (T4 GPU) for fine-tuning and embedding extraction. Local Python for orchestration, clustering, and visualization.

## Constraints

- **GPU Memory**: T4 has 16GB VRAM — requires 4-bit quantization for 7B model, batch size limited to ~4-8
- **Training Time**: Must complete fine-tuning in <30min on T4 — limits to ~3K training samples, 2 epochs
- **Token Length**: 128 tokens max per document to fit memory constraints
- **Framework**: Must use both CrewAI and LangGraph (learning objective)

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Mistral-7B over LLaMA 3 | Widely available, good baseline, permissive license | — Pending |
| Contrastive learning over next-token prediction | Directly optimizes embedding quality for clustering | — Pending |
| LangGraph as workflow controller, CrewAI agents as nodes | Clean separation — LangGraph handles state/routing, CrewAI handles agent logic | — Pending |
| Colab for GPU, local for orchestration | Pragmatic — no local GPU needed | — Pending |

---
*Last updated: 2026-03-03 after initialization*
