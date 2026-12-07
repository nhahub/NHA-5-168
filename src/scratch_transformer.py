"""
Transformer encoder built from scratch (DEC-15, FR-6A): no pretrained weights, and the
multi-head self-attention is written by hand (checked against torch.nn.MultiheadAttention in the tests).

    ids (batch, length)
     -> token embedding * sqrt(d_model) + sinusoidal positional encoding
     -> dropout
     -> N encoder blocks (Pre-LN):  x = x + Attention(LayerNorm(x))
                                    x = x + FeedForward(LayerNorm(x))
     -> final LayerNorm
     -> mean pooling over the real tokens (padding excluded)
     -> dropout -> Linear -> logits (batch, number_of_classes)

One model per target (DEC-1): one for the document type, one for the department.
Padding id is 0 ([PAD]); the padding mask is True where a position is padding.
"""

import math

import torch
from torch import nn


# ====================================================================== 1. positions
def sinusoidal_positional_encoding(max_length, d_model):
    """
    (max_length, d_model) table, fixed (not learned), from "Attention Is All You Need":
        PE[position, 2i]     = sin(position / 10000^(2i / d_model))
        PE[position, 2i + 1] = cos(position / 10000^(2i / d_model))
    Each dimension pair is a sine wave of a different speed, so every position gets a unique pattern.
    """
    table = torch.zeros(max_length, d_model)
    for position in range(max_length):
        for i in range(0, d_model, 2):
            angle = position / (10000 ** (i / d_model))
            table[position, i] = math.sin(angle)
            if i + 1 < d_model:
                table[position, i + 1] = math.cos(angle)
    return table


# ====================================================================== 2. attention, by hand
class MultiHeadSelfAttention(nn.Module):
    """
    Every token looks at every (non-padding) token and takes a weighted mix of them.

        Q = x Wq,  K = x Wk,  V = x Wv                  (batch, length, d_model)
        split into heads                                (batch, heads, length, head_dim)
        scores = Q K^T / sqrt(head_dim)                 (batch, heads, length, length)
        scores at padding keys = -inf                   (a softmax weight of 0)
        weights = softmax(scores) over the keys
        out = weights V, heads joined back, then Wo     (batch, length, d_model)
    """

    def __init__(self, d_model, heads, dropout):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError("d_model must be divisible by heads")
        self.heads = heads
        self.head_dim = d_model // heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        """(batch, length, d_model) -> (batch, heads, length, head_dim)"""
        batch, length, _ = x.shape
        x = x.view(batch, length, self.heads, self.head_dim)
        return x.transpose(1, 2)

    def join_heads(self, x):
        """(batch, heads, length, head_dim) -> (batch, length, d_model)"""
        batch, _, length, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, length, self.heads * self.head_dim)

    def forward(self, x, padding_mask, return_weights=False):
        queries = self.split_heads(self.query(x))
        keys = self.split_heads(self.key(x))
        values = self.split_heads(self.value(x))

        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # padding_mask (batch, length) -> (batch, 1, 1, length): hide padding KEYS from every query
        scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        mixed = torch.matmul(weights, values)
        result = self.output(self.join_heads(mixed))
        if return_weights:
            return result, weights
        return result


# ====================================================================== 3. one encoder block
class EncoderBlock(nn.Module):
    """Pre-LN block: LayerNorm BEFORE each sub-layer, the residual adds the un-normalized input."""

    def __init__(self, d_model, heads, feed_forward, dropout):
        super().__init__()
        self.norm_attention = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, heads, dropout)
        self.norm_feed_forward = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, feed_forward),
            nn.GELU(),
            nn.Linear(feed_forward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask):
        x = x + self.dropout(self.attention(self.norm_attention(x), padding_mask))
        x = x + self.dropout(self.feed_forward(self.norm_feed_forward(x)))
        return x


# ====================================================================== 4. the classifier
class ScratchTransformerClassifier(nn.Module):
    def __init__(self, vocab_size, number_of_classes, max_length=256, d_model=128, heads=4,
                 layers=2, feed_forward=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.max_length = max_length
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[pad_id].zero_()
        # a buffer: saved with the model, moved with .to(device), never trained
        self.register_buffer("positions", sinusoidal_positional_encoding(max_length, d_model), persistent=False)
        self.input_dropout = nn.Dropout(dropout)

        blocks = []
        for _ in range(layers):
            blocks.append(EncoderBlock(d_model, heads, feed_forward, dropout))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = nn.LayerNorm(d_model)
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, number_of_classes)

    def forward(self, ids):
        """ids (batch, length) with padding = pad_id -> logits (batch, number_of_classes)."""
        length = ids.shape[1]
        if length > self.max_length:
            raise ValueError(f"sequence length {length} > max_length {self.max_length}: truncate first")
        padding_mask = ids == self.pad_id                                   # True = padding

        x = self.embedding(ids) * math.sqrt(self.d_model) + self.positions[:length]
        x = self.input_dropout(x)
        for block in self.blocks:
            x = block(x, padding_mask)
        x = self.final_norm(x)

        # mean pooling over real tokens only
        keep = (~padding_mask).unsqueeze(-1).to(x.dtype)                    # (batch, length, 1)
        summed = (x * keep).sum(dim=1)
        counts = keep.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        return self.classifier(self.head_dropout(pooled))


# ====================================================================== 5. batching
def pad_batch(id_lists, max_length, pad_id=0):
    """
    Lists of ids -> one LongTensor (batch, longest), each list truncated to max_length
    (FR-14: long text is truncated, not rejected) and padded with pad_id.
    The batch is only as long as its longest ticket (dynamic padding), not always max_length.
    """
    truncated = []
    longest = 1
    for ids in id_lists:
        cut = list(ids[:max_length])
        truncated.append(cut)
        if len(cut) > longest:
            longest = len(cut)
    batch = torch.full((len(truncated), longest), pad_id, dtype=torch.long)
    for row in range(len(truncated)):
        if len(truncated[row]) > 0:
            batch[row, :len(truncated[row])] = torch.tensor(truncated[row], dtype=torch.long)
    return batch


def count_parameters(model):
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total = total + parameter.numel()
    return total
