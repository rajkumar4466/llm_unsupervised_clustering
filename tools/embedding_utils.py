"""
Embedding utilities for the LLM Unsupervised Clustering pipeline.

Provides mean pooling, L2 normalization, contrastive pair dataset, and
collator. These are used by both Colab notebooks (fine_tuning.ipynb,
embedding_extraction.ipynb) and are inlined in notebooks since Colab
cannot import from local modules.

Testable locally without GPU — only uses torch CPU operations.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pool last hidden states over non-padding tokens.

    Args:
        hidden_states: [batch, seq_len, hidden_dim] from model output.
        attention_mask: [batch, seq_len] with 1 for real tokens, 0 for padding.

    Returns:
        [batch, hidden_dim] mean-pooled embeddings.
    """
    mask_expanded = attention_mask.unsqueeze(-1).float()  # [batch, seq_len, 1]
    sum_hidden = (hidden_states * mask_expanded).sum(dim=1)  # [batch, hidden_dim]
    sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)  # [batch, 1]
    return sum_hidden / sum_mask


def l2_normalize(embeddings: torch.Tensor) -> torch.Tensor:
    """L2-normalize embeddings for cosine-compatible clustering.

    Args:
        embeddings: [batch, hidden_dim] tensor.

    Returns:
        [batch, hidden_dim] L2-normalized tensor (unit vectors).
    """
    return F.normalize(embeddings, p=2, dim=1)


class ContrastivePairDataset(Dataset):
    """PyTorch Dataset for contrastive anchor-positive pairs.

    Each item returns tokenized anchor and positive as separate fields
    so the collator can pad them independently.

    Args:
        anchors: List of anchor text strings.
        positives: List of positive text strings (same length as anchors).
        tokenizer: HuggingFace tokenizer with pad_token set.
        max_length: Maximum token length for truncation.
    """

    def __init__(self, anchors, positives, tokenizer, max_length=128):
        assert len(anchors) == len(positives), "anchors and positives must have same length"
        self.anchors = anchors
        self.positives = positives
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        anchor_enc = self.tokenizer(
            self.anchors[idx],
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        positive_enc = self.tokenizer(
            self.positives[idx],
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "anchor_input_ids": anchor_enc["input_ids"].squeeze(0),
            "anchor_attention_mask": anchor_enc["attention_mask"].squeeze(0),
            "positive_input_ids": positive_enc["input_ids"].squeeze(0),
            "positive_attention_mask": positive_enc["attention_mask"].squeeze(0),
        }


class ContrastiveCollator:
    """Collator that pads anchor and positive fields independently.

    Pads input_ids with tokenizer.pad_token_id and attention_mask with 0.

    Args:
        tokenizer: HuggingFace tokenizer with pad_token_id set.
    """

    def __init__(self, tokenizer):
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, batch):
        anchor_ids = [item["anchor_input_ids"] for item in batch]
        anchor_masks = [item["anchor_attention_mask"] for item in batch]
        positive_ids = [item["positive_input_ids"] for item in batch]
        positive_masks = [item["positive_attention_mask"] for item in batch]

        return {
            "anchor_input_ids": torch.nn.utils.rnn.pad_sequence(
                anchor_ids, batch_first=True, padding_value=self.pad_token_id
            ),
            "anchor_attention_mask": torch.nn.utils.rnn.pad_sequence(
                anchor_masks, batch_first=True, padding_value=0
            ),
            "positive_input_ids": torch.nn.utils.rnn.pad_sequence(
                positive_ids, batch_first=True, padding_value=self.pad_token_id
            ),
            "positive_attention_mask": torch.nn.utils.rnn.pad_sequence(
                positive_masks, batch_first=True, padding_value=0
            ),
        }
