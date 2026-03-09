# Centralized configuration constants for the LLM Unsupervised Clustering pipeline.
# Set HF_REPO_ID in .env to your actual HuggingFace username and repo name before running.

import os

# HuggingFace Hub repository for pushing the preprocessed dataset
# Reads from HF_REPO_ID in .env; falls back to placeholder if unset
HF_REPO_ID = os.environ.get("HF_REPO_ID", "rajkumar4466/20ng-contrastive")

# Local directory paths (relative to project root)
DATA_DIR = "data"
ARTIFACT_DIR = "artifacts"

# Data preprocessing parameters
NUM_PAIRS = 3000    # Target number of contrastive pairs (~3000)
MIN_WORDS = 20      # Filter threshold: discard documents shorter than this
MAX_WORDS = 256     # Truncation limit: cap documents at this many words

# Secondary filter for contrastive pair halves
MIN_HALF_WORDS = 10  # Discard pairs where either half has fewer than this many words
