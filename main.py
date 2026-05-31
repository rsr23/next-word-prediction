"""
main.py
-------
End-to-end runner: download -> preprocess -> build model -> train -> generate.

All configuration lives in `config.py`. Edit there to change anything.

Usage
-----
    python main.py

After training completes,`best_model.pt`, `results.txt` and `history.json` are written to `output/`.
`best_model.pt` holds the checkpoint with the lowest val perplexity.
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch

import config
from data import prepare_data, tokenize
from generate import format_top5_trace, generate_text
from model import LSTMAttentionLM
from train import train_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed(config.RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------ data
    train_ds, val_ds, vocab, stats = prepare_data(
        corpus_path=config.CORPUS_PATH,
        corpus_url=config.CORPUS_URL,
        seq_len=config.SEQ_LEN,
        min_count=config.MIN_COUNT,
        val_frac=config.VAL_FRAC,
    )
    print("Data statistics:")
    for k, v in stats.items():
        print(f"  {k:>20}: {v:,}" if isinstance(v, int) else f"  {k:>20}: {v}")
    print()

    # ----------------------------------------------------------------- model
    model = LSTMAttentionLM(
        vocab_size=len(vocab),
        embed_dim=config.EMBED_DIM,
        hidden_dim=config.HIDDEN_DIM,
        attn_dim=config.ATTN_DIM,
        dropout=config.DROPOUT,
        pad_id=vocab.pad_id,
    ).to(device)
    print(f"Model parameters: {model.num_parameters():,}\n")

    # --------------------------------------------------------------- training
    history = train_model(
        model, train_ds, val_ds,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        lr=config.LR,
        weight_decay=config.WEIGHT_DECAY,
        grad_clip=config.GRAD_CLIP,
        pad_id=vocab.pad_id,
        patience=config.PATIENCE,
        device=device,
        checkpoint_path=config.CHECKPOINT_PATH,
    )

    # Save history for later inspection / plotting
    with open(config.HISTORY_PATH, "w") as f:
        json.dump({"train": history.train, "val": history.val, "stats": stats}, f, indent=2)

    # Per-metric plots (train vs val overlaid on each)
    from plots import plot_training_history
    plot_paths = plot_training_history(history, config.PLOTS_DIR)
    print(f"Wrote plots to {config.PLOTS_DIR}/: " + ", ".join(os.path.basename(p) for p in plot_paths.values()))

    # -------------------------------------------------------------- generation
    print("\n" + "=" * 78)
    print("GENERATED TEXT EXAMPLES")
    print("=" * 78)

    samples = []
    for i, seed_text in enumerate(config.SEED_PHRASES, 1):
        output, top5 = generate_text(
            seed_text, config.GEN_LENGTH, model,
            vocab=vocab, seq_len=config.SEQ_LEN, device=device,
            strategy=config.GEN_STRATEGY, top_k=config.TOP_K,
            temperature=config.TEMPERATURE, seed=config.RANDOM_SEED + i,
        )
        print(f"\n[Example {i}] Seed: \"{seed_text}\"")
        print(output)
        samples.append({"seed": seed_text, "output": output, "top5": top5})

    # ---- Detailed top-5 trace for the first example (per spec requirement) -
    print("\n" + "=" * 78)
    print("STEP-BY-STEP TOP-5 TRACE  (Example 1)")
    print("=" * 78)
    first = samples[0]
    generated_tokens = tokenize(first["output"])[len(tokenize(first["seed"].lower())):]
    trace = format_top5_trace(first["seed"], first["top5"], generated_tokens)
    print(trace)

    # ------------------------------------------------------------ persist all
    final_train = history.train[-1]
    final_val = history.val[-1]
    best_val_ppl = min(h["perplexity"] for h in history.val)
    best_val_acc = max(h["accuracy"] for h in history.val)
    best_val_top5 = max(h["top5_accuracy"] for h in history.val)

    with open(config.RESULTS_PATH, "w") as f:
        f.write("Final metrics\n=============\n")
        f.write(f"Parameters         : {model.num_parameters():,}\n")
        f.write(f"Vocab size         : {len(vocab):,}\n")
        f.write(f"Train sequences    : {len(train_ds):,}\n")
        f.write(f"Val sequences      : {len(val_ds):,}\n\n")
        f.write(f"Final train loss   : {final_train['loss']:.4f}\n")
        f.write(f"Final train top-1  : {final_train['accuracy']:.4f}\n")
        f.write(f"Final train top-5  : {final_train['top5_accuracy']:.4f}\n")
        f.write(f"Final train ppl    : {final_train['perplexity']:.2f}\n")
        f.write(f"Final val loss     : {final_val['loss']:.4f}\n")
        f.write(f"Final val top-1    : {final_val['accuracy']:.4f}\n")
        f.write(f"Final val top-5    : {final_val['top5_accuracy']:.4f}\n")
        f.write(f"Final val ppl      : {final_val['perplexity']:.2f}\n")
        f.write(f"Best  val top-1    : {best_val_acc:.4f}\n")
        f.write(f"Best  val top-5    : {best_val_top5:.4f}\n")
        f.write(f"Best  val ppl      : {best_val_ppl:.2f}\n\n")
        f.write("Generated samples\n=================\n")
        for i, s in enumerate(samples, 1):
            f.write(f"\n[{i}] Seed: \"{s['seed']}\"\n{s['output']}\n")
        f.write("\nStep-by-step top-5 (Example 1)\n==============================\n")
        f.write(trace + "\n")

    print(f"\nWrote {config.RESULTS_PATH} and {config.HISTORY_PATH}.")


if __name__ == "__main__":
    main()
