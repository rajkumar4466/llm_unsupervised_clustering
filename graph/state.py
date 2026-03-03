from typing import TypedDict, Optional


class PipelineState(TypedDict, total=False):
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

    # === Phase 2: Fine-tuning artifacts ===
    lora_checkpoint_path: Optional[str]       # Drive path to LoRA adapter directory
    fine_tuning_complete: Optional[bool]      # Sentinel: True after training verified
    loss_curve_path: Optional[str]            # Drive path to loss_curve.json
    finetuned_embeddings_path: Optional[str]  # Drive path to fine-tuned .npy file
    base_embeddings_path: Optional[str]       # Drive path to base model .npy file
    embedding_shape: Optional[tuple]          # (n_samples, hidden_dim) for validation
    embedding_variance: Optional[float]       # std() of fine-tuned embeddings (>0.01 = healthy)

    # === Phase 3: Clustering artifacts (future) ===
    cluster_labels_path: Optional[str]
    cluster_model_path: Optional[str]
    eval_metrics: Optional[dict]
    plots_dir: Optional[str]

    # === Runtime flags ===
    error: Optional[str]
