# Sherlock LSTM — Next-Word Prediction

Next-word language model trained on *The Adventures of Sherlock Holmes*
(Project Gutenberg) using a single-layer LSTM with additive (Bahdanau)
attention and tied input/output embeddings, in PyTorch.

## Repository layout

```
.
├── README.md          
├── REPORT.md          Approach, design decisions, final metrics, samples.
├── pyproject.toml     uv dependency management.
│
├── config.py          Single source of truth for ALL defaults.
│
├── data.py            Download, clean, tokenize, vocab, Dataset.
├── model.py           LSTM + AdditiveAttention model.
├── train.py           Training & evaluation loops (loss / top-1 / top-5 / perplexity).
├── generate.py        generate_text(...) with top-5 reporting.
├── plots.py           Training-curve plotting helpers.
│
├── main.py            End-to-end runner (download -> train -> generate -> plot).
└── inference.py       CLI: load checkpoint, generate from a seed phrase.
```

## How to run

```bash
# 1. Sync dependencies (uv reads pyproject.toml)
uv sync

# 2. Train end-to-end. Edit config.py first if you want to change anything.
uv run python main.py

# 3. Generate from a seed phrase using the trained checkpoint
uv run python inference.py --seed "I saw Holmes"
uv run python inference.py --seed "my dear watson" --max-len 50 --strategy top_k
```

## Where settings live

**Everything configurable is in `config.py`.** \
vocabulary cut-off, model size, learning rate, generation
temperature, or anything else — edit `config.py` once and every script
picks it up.

`inference.py` exposes only the three things that genuinely vary per
invocation:

| flag           | default            | meaning                       |
|----------------|--------------------|-------------------------------|
| `--seed`       | (required)         | seed phrase to start from     |
| `--max-len`    | `config.GEN_LENGTH`| words to generate             |
| `--strategy`   | `config.GEN_STRATEGY` | `top_k` or `greedy`        |

## Outputs from `main.py`

| File / dir         | Content                                                       |
|--------------------|---------------------------------------------------------------|
| `data/sherlock.txt`     | Corpus, cached on first run (downloaded from Project Gutenberg). |
| `output/best_model.pt`    | Checkpoint at the epoch with the lowest validation perplexity. |
| `output/history.json`     | Per-epoch train/val loss, top-1, top-5, perplexity.            |
| `output/results.txt`      | Final metrics + 5 generated samples + top-5 trace.             |
| `plots/loss.png`         | Cross-entropy curves (train vs val).               |
| `plots/top1.png`         | Top-1 accuracy curves.                             |
| `plots/top5.png`         | Top-5 accuracy curves.                             |
| `plots/perplexity.png`   | Perplexity curves (log scale).                     |

## What the model does

Given a context of 30 words it predicts the next word. The LSTM produces hidden states for every timestep. \
An additive attention layer uses the final hidden state as the *query* and the full sequence of hidden states as *keys/values* to compute a context vector.\
The context is concatenated with the final hidden state, passed through a tanh combine layer, and projected back to vocabulary via the (tied) embedding matrix.
