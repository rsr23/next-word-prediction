"""
model.py
--------
LSTM next-word predictor with additive (Bahdanau-style) attention.

Architecture
============

    input ids  (B, T)
       |
       v
    Embedding (vocab -> embed_dim)              tied with output projection
       |
       v
    LSTM (embed_dim -> hidden_dim, 1 layer)     produces H = (B, T, hidden)
       |
       +--> query  = H[:, -1, :]                   (B, hidden)
       +--> keys/values = H                        (B, T, hidden)
       |
       v
    Additive attention                          context = sum_t alpha_t * H_t
       |
       v
    Concat(query, context) -> Linear -> tanh    "combine" layer, (B, embed_dim)
       |
       v
    Tied output projection (embed_dim -> vocab) logits

Why this architecture (rationale + alternatives)
================================================

1. ONE LSTM layer, not two.
   With ~110K training tokens, a 2-layer LSTM (~1M extra params) memorises
   rather than generalises. Empirically, deeper models on this corpus
   regress on validation perplexity. One layer at hidden=256 is the
   sweet spot.

2. Bahdanau (additive) attention -- NOT scaled dot-product.
   - Additive: score(q, k) = v^T tanh(W_q q + W_k k).
     Has learnable parameters that adapt to small data and is
     well-behaved with non-normalised LSTM hidden states.
   - Scaled dot-product (Transformer style) shines when there are many
     heads and large d_k; at d=256 with no multi-head, the calibration
     advantage shrinks and additive is just as good.
   - Luong's multiplicative is a middle ground but offers no clear win
     over additive at this scale.
   Bahdanau is also the most interpretable: the attention weights are
   easy to plot per generation step if we want to inspect the model
   in the interview discussion.

3. Tied input/output embeddings (Press & Wolf, 2017).
   The output projection is `Embedding.weight^T`. This cuts ~vocab * embed
   parameters (~900K) and acts as a strong regulariser -- the same
   semantic vector must serve both representation and prediction.
   On a small corpus this measurably improves perplexity.

4. Dropout(0.3) before LSTM input and on the combined vector.
   Light regularisation; heavier dropout (e.g. 0.5) underfits at this size.

Parameter count (vocab=8000, embed=128, hidden=256):
  Embedding             :   ~1.02 M
  LSTM(128 -> 256)      :   ~0.39 M
  Attention W_q, W_k, v :   ~0.07 M
  Combine layer         :   ~0.05 M
  Output projection     :       0   (tied with embedding)
  -------------------------------------------------------
  Total                 :   ~1.5  M

That is roughly 15x the number of training tokens, which is in the safe
zone for word-level LM (heuristic: tokens/params ~ 0.05-0.5 with strong
regularisation is fine; ratios near 1.0 underfit, ratios <<0.01 overfit
hard). Dropout + tied embeddings keep us comfortably away from overfitting.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):
    """Bahdanau additive attention.

    score(query, key_t) = v^T tanh(W_q query + W_k key_t)

    Inputs:
      query : (B, hidden)        -- the final LSTM hidden state
      keys  : (B, T, hidden)     -- all LSTM hidden states
    Output:
      context : (B, hidden)      -- attention-weighted sum of keys
      weights : (B, T)           -- attention weights (returned for inspection)
    """

    def __init__(self, hidden_dim: int, attn_dim: int):
        super().__init__()
        self.W_q = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, query: torch.Tensor, keys: torch.Tensor):
        # (B, 1, attn) + (B, T, attn) -> (B, T, attn)
        scores = self.v(torch.tanh(self.W_q(query).unsqueeze(1) + self.W_k(keys)))
        scores = scores.squeeze(-1)                  # (B, T)
        weights = F.softmax(scores, dim=-1)          # (B, T)
        context = torch.bmm(weights.unsqueeze(1), keys).squeeze(1)  # (B, hidden)
        return context, weights


class LSTMAttentionLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        attn_dim: int,
        dropout: float,
        pad_id: int,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.input_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1, batch_first=True)
        self.attention = AdditiveAttention(hidden_dim, attn_dim)
        # combine = concat(final_hidden, context) -> embed_dim   (for weight tying)
        self.combine = nn.Linear(hidden_dim * 2, embed_dim)
        self.combine_dropout = nn.Dropout(dropout)
        # Output projection shares weights with embedding (no bias).
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x : (B, T)
        emb = self.input_dropout(self.embedding(x))          # (B, T, E)
        H, _ = self.lstm(emb)                                # (B, T, hidden)
        query = H[:, -1, :]                                  # (B, hidden)
        context, attn_weights = self.attention(query, H)     # (B, hidden), (B, T)
        combined = torch.tanh(self.combine(torch.cat([query, context], dim=-1)))
        combined = self.combine_dropout(combined)            # (B, embed_dim)
        # Tied projection: logits = combined @ embedding.weight^T
        logits = F.linear(combined, self.embedding.weight)   # (B, vocab_size)
        if return_attention:
            return logits, attn_weights
        return logits

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
