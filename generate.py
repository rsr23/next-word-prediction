"""
generate.py
-----------
Text generation utilities.

The required signature
======================

    generate_text(seed_text, max_phrase_len, model) -> (output_text, words_and_probabilities)

Extended it with `vocab`, `device`, and sampling-strategy parameters so the
function is actually usable. `words_and_probabilities` is a list -- one entry
per generated word -- of [(word, probability), ...] pairs for the **top 5
candidates by raw probability** at that step (regardless of which one we
sampled).

Sampling strategy
=================
Pure greedy (argmax every step) on a small LSTM tends to collapse into
repetitive loops -- exactly the "models models models" failure mode the
assignment warns against. Therefore, default to **top-k=10 sampling with
temperature 0.8**, which preserves coherence (only plausible words are
ever sampled) while breaking the loop. Greedy is still available via
`strategy='greedy'` for deterministic demos.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

from data import tokenize


# Tokens we don't want the model to ever output (they'd just appear as gibberish
# in the generated text).
def _build_blocked_ids(vocab) -> List[int]:
    blocked = [vocab.pad_id, vocab.unk_id]
    return blocked


def _detokenize(tokens: List[str]) -> str:
    """Join tokens into a readable string, attaching punctuation correctly."""
    out = []
    for tok in tokens:
        if tok in {".", ",", "!", "?", ";", ":", ")"} and out:
            out[-1] = out[-1] + tok
        elif tok in {"(", '"'} and out:
            out.append(tok)
        else:
            out.append(tok)
    return " ".join(out)


def _prepare_context(seed_text: str, vocab, seq_len: int, device) -> torch.Tensor:
    """Tokenize seed; keep its natural length (the LSTM accepts variable T).

    I deliberately do NOT pad short seeds up to `seq_len`: the model never
    saw <pad> tokens during training, and feeding 27 leading pads for a
    3-word seed would corrupt both the LSTM state and the attention pooling.
    Long seeds are trimmed to the last seq_len tokens.
    """
    tokens = tokenize(seed_text.lower())
    if not tokens:
        raise ValueError("Seed text produced no tokens.")
    ids = vocab.encode(tokens)
    if len(ids) > seq_len:
        ids = ids[-seq_len:]
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, t)


@torch.no_grad()
def generate_text(
    seed_text: str,
    max_phrase_len: int,
    model,
    *,
    vocab,
    seq_len: int,
    device: str,
    strategy: str,                  # 'greedy' | 'top_k'
    top_k: int,
    temperature: float,
    seed: int | None = None,
) -> Tuple[str, List[List[Tuple[str, float]]]]:
    """Generate `max_phrase_len` new tokens after `seed_text`.

    Returns
    -------
    output_text : str
        The seed followed by the generated continuation.
    words_and_probabilities : List[List[(word, prob)]]
        For each generated step, the top-5 candidates with their probabilities
        as the model saw them (taken from the full softmax over the vocab).
    """
    if seed is not None:
        torch.manual_seed(seed)

    model.eval()
    context = _prepare_context(seed_text, vocab, seq_len, device)  # (1, T)

    seed_tokens = tokenize(seed_text.lower())
    generated_tokens: List[str] = []
    top5_per_step: List[List[Tuple[str, float]]] = []

    blocked = _build_blocked_ids(vocab)

    for _ in range(max_phrase_len):
        logits = model(context)                       # (1, V)
        logits = logits.squeeze(0)                    # (V,)

        # Mask out tokens we never want to emit
        logits[blocked] = -float("inf")

        # Full-softmax probabilities (used for the top-5 report -- temperature
        # only affects the *sampling* distribution, not the reported one)
        full_probs = F.softmax(logits, dim=-1)
        top5_vals, top5_idx = torch.topk(full_probs, k=5)
        top5_per_step.append([
            (vocab.itos[i.item()], float(v.item()))
            for i, v in zip(top5_idx, top5_vals)
        ])

        # Choose next token according to strategy
        if strategy == "greedy":
            next_id = int(logits.argmax().item())
        elif strategy == "top_k":
            scaled = logits / max(temperature, 1e-6)
            topk_vals, topk_idx = torch.topk(scaled, k=top_k)
            probs = F.softmax(topk_vals, dim=-1)
            choice = torch.multinomial(probs, num_samples=1).item()
            next_id = int(topk_idx[choice].item())
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        generated_tokens.append(vocab.itos[next_id])

        # Grow context; trim from the left only once it exceeds seq_len.
        next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
        context = torch.cat([context, next_tensor], dim=1)
        if context.size(1) > seq_len:
            context = context[:, -seq_len:]

    output_text = _detokenize(seed_tokens + generated_tokens)
    return output_text, top5_per_step


def format_top5_trace(seed_text: str, top5_per_step, generated_words: List[str]) -> str:
    """Produce a human-readable step-by-step trace for the report."""
    lines = [f'Seed: "{seed_text}"', ""]
    for i, (chosen, top5) in enumerate(zip(generated_words, top5_per_step), 1):
        ranked = ", ".join(f"{w} ({p:.3f})" for w, p in top5)
        lines.append(f"Step {i:2d}  picked '{chosen}'    top-5: {ranked}")
    return "\n".join(lines)
