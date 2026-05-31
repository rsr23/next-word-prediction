"""
train.py
--------
Training and evaluation loops.

Metrics tracked per epoch
=========================
  - loss        : average cross-entropy per token
  - accuracy    : top-1 accuracy on the target word
  - perplexity  : exp(loss)  -- the standard LM metric

Training choices
================
  - Optimizer   : Adam, lr=1e-3.  Adam is the default safe choice for
                  small LSTM language models; SGD with momentum works
                  but needs careful lr scheduling for similar results.
  - Loss        : CrossEntropyLoss with `ignore_index=pad_id`.  No padding
                  is currently produced by build_sequences, but setting it
                  is cheap defence-in-depth.
  - Clipping    : max_norm=5.0 grad-norm clipping. LSTMs occasionally see
                  gradient spikes; clipping prevents catastrophic updates.
  - Early stop  : keep the checkpoint with the lowest validation
                  perplexity; stop if no improvement for `patience` epochs.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float       # top-1
    top5_accuracy: float  # top-5: target in the model's 5 most likely picks
    perplexity: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "loss": self.loss,
            "accuracy": self.accuracy,
            "top5_accuracy": self.top5_accuracy,
            "perplexity": self.perplexity,
        }


@dataclass
class TrainingHistory:
    train: List[Dict[str, float]] = field(default_factory=list)
    val: List[Dict[str, float]] = field(default_factory=list)


def _run_epoch(model, loader, criterion, optimizer, device, train: bool,
               grad_clip: float = 0.0) -> EpochMetrics:
    """Single pass over `loader`. If train=True, performs back-prop.

    Tracks loss, top-1 accuracy, top-5 accuracy, and perplexity.
    Top-5 is the standard companion metric to perplexity for language models:
    next-word prediction is high-entropy, so being "in the top 5" is a
    fairer signal of whether the model has the right idea than top-1.
    """
    model.train(train)
    total_loss = 0.0
    total_correct_top1 = 0
    total_correct_top5 = 0
    total_tokens = 0

    grad_ctx = torch.enable_grad() if train else torch.no_grad()
    with grad_ctx:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)                       # (B, V)
            loss = criterion(logits, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

            batch = y.size(0)
            total_loss += loss.item() * batch
            # Top-k correctness: target appears among the k highest-logit picks
            top5 = logits.topk(5, dim=-1).indices                  # (B, 5)
            correct_top5 = (top5 == y.unsqueeze(1)).any(dim=-1)    # (B,)
            total_correct_top1 += (logits.argmax(dim=-1) == y).sum().item()
            total_correct_top5 += correct_top5.sum().item()
            total_tokens += batch

    avg_loss = total_loss / total_tokens
    top1 = total_correct_top1 / total_tokens
    top5 = total_correct_top5 / total_tokens
    perplexity = math.exp(min(avg_loss, 20))  # cap to avoid overflow on bad runs
    return EpochMetrics(avg_loss, top1, top5, perplexity)


def train_model(
    model: nn.Module,
    train_ds,
    val_ds,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    pad_id: int,
    patience: int,
    device: str,
    checkpoint_path: str,
) -> TrainingHistory:
    """Train with early stopping on validation perplexity."""
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = TrainingHistory()
    best_val_ppl = float("inf")
    epochs_since_improve = 0

    print(f"Training on {device} | params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train sequences: {len(train_ds):,} | Val sequences: {len(val_ds):,}")
    print("-" * 96)
    print(f"{'epoch':>5} {'tr_loss':>8} {'tr_top1':>8} {'tr_top5':>8} {'tr_ppl':>8}"
          f" {'va_loss':>8} {'va_top1':>8} {'va_top5':>8} {'va_ppl':>8} {'time':>6}")
    print("-" * 96)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = _run_epoch(model, train_loader, criterion, optimizer, device,
                        train=True, grad_clip=grad_clip)
        va = _run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        dt = time.time() - t0

        history.train.append(tr.as_dict())
        history.val.append(va.as_dict())

        print(f"{epoch:5d} {tr.loss:8.4f} {tr.accuracy:8.4f} {tr.top5_accuracy:8.4f}"
              f" {tr.perplexity:8.2f} {va.loss:8.4f} {va.accuracy:8.4f}"
              f" {va.top5_accuracy:8.4f} {va.perplexity:8.2f} {dt:5.1f}s")

        # Early stopping bookkeeping
        if va.perplexity < best_val_ppl:
            best_val_ppl = va.perplexity
            epochs_since_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                print(f"Early stopping: no val improvement for {patience} epochs.")
                break

    # Load best weights back into the model
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"Best val perplexity: {best_val_ppl:.2f}  (weights restored)")
    return history
