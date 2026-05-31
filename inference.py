"""
inference.py
------------
Load the trained checkpoint and generate text from a seed phrase.

Usage
-----
    python inference.py --seed "I saw Holmes"
    python inference.py --seed "my dear watson" --max-len 50 --strategy top_k
"""
import argparse

import torch

import config
from data import prepare_data, tokenize
from generate import format_top5_trace, generate_text
from model import LSTMAttentionLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, help='Seed phrase, e.g. "I saw Holmes".')
    parser.add_argument("--max-len", type=int, default=config.GEN_LENGTH)
    parser.add_argument("--strategy", choices=["top_k", "greedy"], default=config.GEN_STRATEGY)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Rebuild vocab (deterministic from the cached corpus) and load model.
    _, _, vocab, _ = prepare_data(
        corpus_path=config.CORPUS_PATH,
        corpus_url=config.CORPUS_URL,
        seq_len=config.SEQ_LEN,
        min_count=config.MIN_COUNT,
        val_frac=config.VAL_FRAC,
    )
    model = LSTMAttentionLM(
        vocab_size=len(vocab),
        embed_dim=config.EMBED_DIM,
        hidden_dim=config.HIDDEN_DIM,
        attn_dim=config.ATTN_DIM,
        dropout=config.DROPOUT,
        pad_id=vocab.pad_id,
    ).to(device)
    model.load_state_dict(torch.load(config.CHECKPOINT_PATH, map_location=device))
    model.eval()

    output, top5 = generate_text(
        args.seed, args.max_len, model,
        vocab=vocab, seq_len=config.SEQ_LEN, device=device,
        strategy=args.strategy, top_k=config.TOP_K, temperature=config.TEMPERATURE,
    )

    print("Generated:")
    print(output)
    print()
    print("Step-by-step top-5:")
    generated = tokenize(output)[len(tokenize(args.seed.lower())):]
    print(format_top5_trace(args.seed, top5, generated))


if __name__ == "__main__":
    main()
