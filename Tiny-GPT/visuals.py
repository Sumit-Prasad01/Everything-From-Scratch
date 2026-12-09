import math
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from logger import get_logger

logger = get_logger(__name__)

# directory where every visualization produced during training is saved
VISUALS_DIR = os.path.join("artifacts", "visuals")

# histories filled in by the training loop
history = {
    "train_step": [],
    "train_loss": [],
    "eval_step": [],
    "eval_train": [],
    "eval_val": [],
    "grad_step": [],
    "grad_norm": [],
}
per_group_grad_norm = {}

# attention capture state
ATTENTION_STORE = {}
ATTENTION_TOKENS = 64


def _save_figure(fig, filename):
    os.makedirs(VISUALS_DIR, exist_ok=True)
    path = os.path.join(VISUALS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved visualization: {path}")


def _moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < window:
        return values, np.arange(len(values))
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    offsets = np.arange(len(smoothed)) + window - 1
    return smoothed, offsets


def _format_char(ch):
    return ch if ch.isprintable() and not ch.isspace() else repr(ch)


def _weight_group(name):
    if "token_embedding" in name:
        return "Token embeddings"
    if "position_embedding" in name:
        return "Position embeddings"
    if ".sa." in name:
        return "Attention"
    if ".ffwd." in name:
        return "Feed forward"
    if ".ln" in name or name.startswith("ln_"):
        return "LayerNorm"
    if "lm_head" in name:
        return "LM head"
    return "Other"


def _grad_group(name):
    parts = name.split(".")
    if parts[0] == "blocks":
        layer = int(parts[1])
        if "sa" in parts:
            return f"block{layer:02d}.attn"
        if "ffwd" in parts:
            return f"block{layer:02d}.ffwd"
        if any(part.startswith("ln") for part in parts):
            return f"block{layer:02d}.ln"
        return f"block{layer:02d}.other"
    if "token_embedding" in name:
        return "token_emb"
    if "position_embedding" in name:
        return "pos_emb"
    if "lm_head" in name:
        return "lm_head"
    if name.startswith("ln_f"):
        return "ln_f"
    return "other"


def compute_grad_norms(model):
    """Return the total gradient norm and a per-group breakdown."""
    group_sq = {_grad_group(name): 0.0 for name, _ in model.named_parameters()}
    total_sq = 0.0
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        norm = param.grad.detach().norm(2).item()
        total_sq += norm * norm
        group_sq[_grad_group(name)] += norm * norm
    total_norm = math.sqrt(total_sq)
    group_norms = {group: math.sqrt(value) for group, value in sorted(group_sq.items())}
    return total_norm, group_norms


def record_eval(step, losses):
    """Record train and validation losses at an evaluation step."""
    train_loss = losses["train"].item() if hasattr(losses["train"], "item") else float(losses["train"])
    val_loss = losses["val"].item() if hasattr(losses["val"], "item") else float(losses["val"])
    history["eval_step"].append(step)
    history["eval_train"].append(train_loss)
    history["eval_val"].append(val_loss)


def record_step(step, loss, model, is_eval=False):
    """Record per-step training loss and gradient norms."""
    loss_val = loss.item() if hasattr(loss, "item") else float(loss)
    total_grad_norm, group_grad_norms = compute_grad_norms(model)
    history["train_step"].append(step)
    history["train_loss"].append(loss_val)
    history["grad_step"].append(step)
    history["grad_norm"].append(total_grad_norm)

    if is_eval:
        for group, value in group_grad_norms.items():
            per_group_grad_norm.setdefault(group, []).append(value)


def plot_data_character_distribution(text):
    """Bar chart of how often each character occurs in the training corpus."""
    counts = Counter(text)
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    labels = [_format_char(ch) for ch, _ in ordered]
    values = [count for _, count in ordered]

    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.22), 5))
    ax.bar(range(len(labels)), values, color="tab:purple", alpha=0.85)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yscale("log")
    ax.set_title("Character frequency in training data")
    ax.set_xlabel("Character")
    ax.set_ylabel("Count (log scale)")
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, "data_character_distribution.png")


def plot_loss_curves():
    """Per-step training loss (raw + smoothed) and periodic train/val loss."""
    if not history["train_loss"] and not history["eval_train"]:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    train_steps = np.asarray(history["train_step"])
    train_loss = np.asarray(history["train_loss"], dtype=float)
    if len(train_loss):
        axes[0].plot(train_steps, train_loss, color="tab:blue", alpha=0.20,
                     linewidth=0.8, label="train loss (per step)")
        window = max(1, min(100, len(train_loss) // 10))
        if window > 1:
            smoothed, offsets = _moving_average(train_loss, window)
            axes[0].plot(train_steps[offsets], smoothed, color="tab:blue",
                         linewidth=2, label=f"smoothed (window={window})")
        axes[0].set_title("Training loss")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Cross-entropy loss")
        axes[0].legend()
        axes[0].grid(alpha=0.25)

    if history["eval_step"]:
        eval_steps = np.asarray(history["eval_step"])
        axes[1].plot(eval_steps, history["eval_train"], "o-",
                     color="tab:blue", label="train")
        axes[1].plot(eval_steps, history["eval_val"], "s-",
                     color="tab:orange", label="validation")
        axes[1].set_title("Estimated loss")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Cross-entropy loss")
        axes[1].legend()
        axes[1].grid(alpha=0.25)

    fig.suptitle("Loss curves", fontsize=13)
    fig.tight_layout()
    _save_figure(fig, "loss_curves.png")


def plot_gradient_norms():
    """Total gradient norm over time and per-parameter-group gradient norms."""
    if not history["grad_norm"]:
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(history["grad_step"], history["grad_norm"],
                 color="tab:red", linewidth=1.2)
    axes[0].set_yscale("log")
    axes[0].set_title("Total gradient norm")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("L2 norm (log scale)")
    axes[0].grid(alpha=0.25)

    non_empty = {g: v for g, v in per_group_grad_norm.items() if len(v)}
    if non_empty:
        groups = sorted(non_empty)
        matrix = np.asarray([non_empty[group] for group in groups], dtype=float)
        image = axes[1].imshow(np.log10(matrix + 1e-12), aspect="auto", cmap="magma")
        axes[1].set_yticks(range(len(groups)))
        axes[1].set_yticklabels(groups, fontsize=7)
        axes[1].set_title("Gradient norm by parameter group")
        axes[1].set_xlabel("Evaluation step")

        n_cols = matrix.shape[1]
        eval_steps = history["eval_step"][-n_cols:]
        tick_positions = np.unique(np.linspace(0, n_cols - 1,
                                               min(n_cols, 8)).astype(int))
        axes[1].set_xticks(tick_positions)
        axes[1].set_xticklabels([str(eval_steps[pos]) for pos in tick_positions],
                                rotation=45, fontsize=8)
        fig.colorbar(image, ax=axes[1], label="log10 gradient norm")

    fig.suptitle("Gradient diagnostics", fontsize=13)
    fig.tight_layout()
    _save_figure(fig, "gradient_norms.png")


def capture_attention_maps(model, get_batch):
    """Run one evaluation batch while recording the attention matrices."""
    ATTENTION_STORE.clear()
    handles = []

    def _make_hook(trace_name):
        def _hook(_module, _inputs, output):
            ATTENTION_STORE[trace_name] = output[0].detach().float().cpu()
        return _hook

    for layer, block in enumerate(model.blocks):
        for head, attention_head in enumerate(block.sa.heads):
            handles.append(
                attention_head.dropout.register_forward_hook(
                    _make_hook(f"L{layer}H{head}")
                )
            )

    was_training = model.training
    model.eval()
    try:
        xb, _ = get_batch("train")
        with torch.no_grad():
            model(xb[:, :ATTENTION_TOKENS])
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)


def plot_attention_maps(model):
    """Grid of causal attention maps for every layer/head."""
    if not ATTENTION_STORE:
        return

    n_layers = len(model.blocks)
    n_heads = len(model.blocks[0].sa.heads)
    fig, axes = plt.subplots(n_layers, n_heads,
                             figsize=(n_heads * 2.4, n_layers * 2.2),
                             squeeze=False)

    image = None
    for layer in range(n_layers):
        for head in range(n_heads):
            ax = axes[layer, head]
            attention = ATTENTION_STORE.get(f"L{layer}H{head}")
            if attention is None:
                ax.axis("off")
                continue
            image = ax.imshow(attention.numpy(), cmap="viridis",
                              vmin=0.0, vmax=1.0, aspect="auto",
                              interpolation="nearest")
            ax.set_title(f"Layer {layer} / Head {head}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Causal self-attention maps (first sample, first "
                 f"{ATTENTION_TOKENS} tokens)", fontsize=13)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.6,
                     label="attention weight")
    _save_figure(fig, "attention_maps.png")


def plot_parameter_distributions(model):
    """Histograms of learned weights grouped by layer type."""
    groups = {}
    for name, param in model.named_parameters():
        groups.setdefault(_weight_group(name), []).append(
            param.detach().float().cpu().numpy().ravel())

    groups = {name: np.concatenate(values)
              for name, values in groups.items() if values}
    if not groups:
        return

    order = ["Token embeddings", "Position embeddings", "Attention",
             "Feed forward", "LayerNorm", "LM head", "Other"]
    groups = {name: groups[name] for name in order if name in groups}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    for ax, (name, values) in zip(axes, groups.items()):
        ax.hist(values, bins=80, color="tab:green", alpha=0.75)
        ax.set_title(f"{name} (n={values.size:,})", fontsize=10)
        ax.set_xlabel("Weight value")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)

    for ax in axes[len(groups):]:
        ax.axis("off")

    fig.suptitle("Parameter distributions after training", fontsize=13)
    fig.tight_layout()
    _save_figure(fig, "parameter_distributions.png")


def plot_token_embeddings(model, itos):
    """2D PCA projection of the learned token embedding table."""
    embeddings = model.token_embedding_table.weight.detach().float().cpu().numpy()
    if embeddings.shape[0] < 2:
        return

    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :2] * s[:2]
    explained = (s ** 2) / np.sum(s ** 2)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(coords[:, 0], coords[:, 1], s=40, color="tab:blue", alpha=0.8)
    for index, (x, y) in enumerate(coords):
        ax.annotate(_format_char(itos[index]), (x, y), fontsize=8,
                    alpha=0.9, xytext=(3, 3), textcoords="offset points")
    ax.set_title("Token embeddings (PCA projection)")
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
    ax.grid(alpha=0.25)
    _save_figure(fig, "token_embeddings_pca.png")
