"""
plots.py
--------
Plot training/validation curves. One figure per metric:

  - loss.png         : cross-entropy loss
  - top1.png         : top-1 accuracy
  - top5.png         : top-5 accuracy
  - perplexity.png   : perplexity (log scale -- values span 400 -> 80 typically)

Each figure overlays the train and validation curves so the
generalisation gap is obvious at a glance.
"""
from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")        # headless backend; no display required
import matplotlib.pyplot as plt


def _plot_metric(
    train_history: List[Dict[str, float]],
    val_history: List[Dict[str, float]],
    key: str,
    title: str,
    ylabel: str,
    path: str,
    log_scale: bool = False,
) -> None:
    epochs = list(range(1, len(train_history) + 1))
    train_vals = [h[key] for h in train_history]
    val_vals = [h[key] for h in val_history]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, train_vals, marker="o", markersize=4, label="train")
    ax.plot(epochs, val_vals,   marker="s", markersize=4, label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_scale:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_training_history(history, out_dir: str) -> Dict[str, str]:
    """Generate one PNG per tracked metric. Returns {metric_name: filepath}."""
    os.makedirs(out_dir, exist_ok=True)

    paths = {
        "loss":       os.path.join(out_dir, "loss.png"),
        "top1":       os.path.join(out_dir, "top1.png"),
        "top5":       os.path.join(out_dir, "top5.png"),
        "perplexity": os.path.join(out_dir, "perplexity.png"),
    }

    _plot_metric(history.train, history.val,
                 key="loss", title="Loss (cross-entropy)",
                 ylabel="loss", path=paths["loss"])

    _plot_metric(history.train, history.val,
                 key="accuracy", title="Top-1 accuracy",
                 ylabel="accuracy", path=paths["top1"])

    _plot_metric(history.train, history.val,
                 key="top5_accuracy", title="Top-5 accuracy",
                 ylabel="accuracy", path=paths["top5"])

    # Perplexity often drops from ~400 -> ~80; log scale keeps later epochs legible.
    _plot_metric(history.train, history.val,
                 key="perplexity", title="Perplexity",
                 ylabel="perplexity (log)", path=paths["perplexity"],
                 log_scale=True)

    return paths
