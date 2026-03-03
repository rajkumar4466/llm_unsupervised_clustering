"""Phase 1 entry point — run the full data preparation pipeline via LangGraph."""

from dotenv import load_dotenv

load_dotenv()

import config
from agents.data_prep_agent import run_data_prep
from graph.workflow import build_graph


def main():
    graph = build_graph(data_prep_fn=run_data_prep)

    initial_state = {
        # Configuration
        "drive_path": config.DATA_DIR,
        "hf_repo_id": config.HF_REPO_ID,
        "num_pairs": config.NUM_PAIRS,
        "min_words": config.MIN_WORDS,
        "max_words": config.MAX_WORDS,
        # Phase 1 data artifacts (populated by agent)
        "corpus_path": None,
        "contrastive_pairs_path": None,
        "true_labels_path": None,
        "hf_dataset_pushed": None,
        # Phase 2 fine-tuning (future)
        "lora_adapter_path": None,
        "fine_tune_complete": None,
        # Phase 2 embedding (future)
        "embeddings_finetuned_path": None,
        "embeddings_base_path": None,
        "embedding_complete": None,
        # Phase 3 clustering (future)
        "cluster_labels_path": None,
        "cluster_model_path": None,
        "eval_metrics": None,
        "plots_dir": None,
        # Runtime
        "error": None,
    }

    result = graph.invoke(initial_state)

    print("\n=== Phase 1 Pipeline Complete ===")
    print(f"  corpus_path:            {result.get('corpus_path')}")
    print(f"  contrastive_pairs_path: {result.get('contrastive_pairs_path')}")
    print(f"  true_labels_path:       {result.get('true_labels_path')}")
    print(f"  hf_dataset_pushed:      {result.get('hf_dataset_pushed')}")
    if result.get("error"):
        print(f"  ERROR: {result['error']}")


if __name__ == "__main__":
    main()
