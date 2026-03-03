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
