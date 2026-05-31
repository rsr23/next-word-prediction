"""
data.py
--------
End-to-end data pipeline for the Sherlock Holmes corpus:

  1. download_corpus()     -> fetch raw text from Project Gutenberg
  2. clean_text()          -> strip Gutenberg header/footer, normalise whitespace
  3. tokenize()            -> regex-based word + punctuation tokenizer
  4. Vocab                 -> word <-> id mapping with <pad>/<unk>
  5. build_sequences()     -> sliding-window (context, target) pairs
  6. NextWordDataset       -> torch.utils.data.Dataset wrapper

Tokenization decision
=====================
We use **word-level** tokenization (regex ``\\w+|[^\\w\\s]``) because:
  - The assignment is "next WORD prediction" -- word units match the task
    directly, and the top-5 predictions are human-readable.
  - With ~110K running words the vocabulary lands around 7-8K after filtering
    rare words; small enough to fit on a laptop, large enough to be expressive.
  - Punctuation is kept as separate tokens; this is important because periods
    and quotation marks carry strong predictive signal in Doyle's prose.

Alternatives considered:
  - Character-level: vocab ~80 chars, but requires very long sequences to learn
    word boundaries; perplexity in the spec (<250) is defined over word units,
    so a character model isn't directly comparable.
  - Subword / BPE: handles OOV elegantly and is standard in modern NLP, but
    reframes the task as "next subword" -- the top-5 list would mix word
    fragments. Overkill for a ~110K-word corpus.
"""
from __future__ import annotations

import os
import re
import urllib.request
from collections import Counter
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------
def download_corpus(path: str, url: str) -> str:
    """Download the corpus to `path` if not already present, return raw text."""
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        print(f"Downloading corpus from {url} ...")
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------
# 2. Clean
# ---------------------------------------------------------------------------
def clean_text(raw: str) -> str:
    """Strip Project Gutenberg header/footer and normalise whitespace.

    Gutenberg files always carry a banner like
        *** START OF THE PROJECT GUTENBERG EBOOK ... ***
        ...book text...
        *** END OF THE PROJECT GUTENBERG EBOOK ... ***
    We slice out exactly the book body.
    """
    start_re = re.compile(r"\*\*\*\s*START OF.*?\*\*\*", re.IGNORECASE)
    end_re = re.compile(r"\*\*\*\s*END OF.*?\*\*\*", re.IGNORECASE)

    start_match = start_re.search(raw)
    end_match = end_re.search(raw)
    if start_match and end_match:
        body = raw[start_match.end():end_match.start()]
    else:
        body = raw  # fallback; better to train on too much than crash

    # Normalise curly quotes/dashes to plain ASCII equivalents so they don't
    # explode the vocabulary with near-duplicates.
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\ufeff": "",
    }
    for src, dst in replacements.items():
        body = body.replace(src, dst)

    body = body.lower()
    body = re.sub(r"\s+", " ", body).strip()
    return body


# ---------------------------------------------------------------------------
# 3. Tokenize
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z']+|[.,!?;:\"()-]")

def tokenize(text: str) -> List[str]:
    """Word + punctuation tokenizer. Keeps apostrophes inside words (don't,
    holmes's) and treats punctuation as its own tokens."""
    return _TOKEN_RE.findall(text)


# ---------------------------------------------------------------------------
# 4. Vocab
# ---------------------------------------------------------------------------
class Vocab:
    """Bidirectional word <-> id mapping with <pad> (id 0) and <unk> (id 1)."""

    def __init__(self, tokens: List[str], min_count: int = 2):
        counter = Counter(tokens)
        # Special tokens FIRST so that pad=0 (used by nn.Embedding padding_idx)
        self.itos: List[str] = [PAD_TOKEN, UNK_TOKEN]
        self.itos += sorted(
            [w for w, c in counter.items() if c >= min_count],
            key=lambda w: (-counter[w], w),  # most frequent first, deterministic
        )
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]
        self.min_count = min_count
        self.total_token_count = sum(counter.values())
        self.dropped_types = sum(1 for c in counter.values() if c < min_count)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: List[str]) -> List[int]:
        unk = self.unk_id
        return [self.stoi.get(t, unk) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.itos[i] for i in ids]


# ---------------------------------------------------------------------------
# 5. Sequence generation  (sliding window, many-to-one)
# ---------------------------------------------------------------------------
def build_sequences(
    token_ids: List[int], seq_len: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sliding window: input = ids[i : i+seq_len], target = ids[i+seq_len].

    Many-to-one framing -- it matches the assignment ("predict THE next word")
    and pairs cleanly with the attention mechanism (final hidden state queries
    the earlier hidden states to produce a single context vector).
    """
    n = len(token_ids) - seq_len
    if n <= 0:
        raise ValueError("Corpus shorter than seq_len -- nothing to train on.")
    X = torch.empty((n, seq_len), dtype=torch.long)
    y = torch.empty((n,), dtype=torch.long)
    for i in range(n):
        X[i] = torch.tensor(token_ids[i : i + seq_len], dtype=torch.long)
        y[i] = token_ids[i + seq_len]
    return X, y


class NextWordDataset(Dataset):
    """Tiny wrapper so DataLoader can shuffle/batch our (context, target) pairs."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        assert X.shape[0] == y.shape[0]
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# 6. Convenience: full preprocessing in one call
# ---------------------------------------------------------------------------
def prepare_data(
    corpus_path: str,
    corpus_url: str,
    seq_len: int,
    min_count: int,
    val_frac: float,
):
    """Run the entire pipeline and return train/val datasets + vocab + stats.

    Train/val split is **by token position** (last `val_frac` of the token
    stream is validation). Random splitting would leak: sliding-window
    sequences overlap by `seq_len - 1` tokens, so a window in the train set
    can share most of its context with one in the val set. Positional split
    avoids that entirely.
    """
    raw = download_corpus(corpus_path, corpus_url)
    text = clean_text(raw)
    tokens = tokenize(text)

    # Build vocab from training portion ONLY (so val/test perplexity is honest)
    split_idx = int(len(tokens) * (1.0 - val_frac))
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:]

    vocab = Vocab(train_tokens, min_count=min_count)

    train_ids = vocab.encode(train_tokens)
    val_ids = vocab.encode(val_tokens)

    X_train, y_train = build_sequences(train_ids, seq_len)
    X_val, y_val = build_sequences(val_ids, seq_len)

    stats = {
        "total_tokens": len(tokens),
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
        "vocab_size": len(vocab),
        "dropped_rare_types": vocab.dropped_types,
        "train_sequences": X_train.shape[0],
        "val_sequences": X_val.shape[0],
        "seq_len": seq_len,
    }
    return NextWordDataset(X_train, y_train), NextWordDataset(X_val, y_val), vocab, stats
