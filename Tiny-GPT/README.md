# Tiny GPT — a character-level Transformer from scratch

A minimal, readable implementation of a GPT-style language model written in plain PyTorch. The project trains on character-level Shakespeare text and includes a from-scratch bigram baseline, a full decoder-only Transformer, and a visualization pipeline that records loss, gradients, attention maps, parameter distributions, and token embeddings during training.

No pretrained weights, no high-level model libraries — just embeddings, causal self-attention, Transformer blocks, and a training loop.

---

## Highlights

- **Two models for comparison:** a bigram baseline and a 10.79M-parameter GPT.
- **Character-level tokenizer** built directly from the corpus (65 unique characters).
- **Causal self-attention** implemented manually, with multi-head attention, residual connections, and pre-LayerNorm blocks.
- **Training diagnostics** saved as PNGs: loss curves, gradient norms, attention maps, parameter histograms, and a PCA of token embeddings.
- **Automatic logging** to date-stamped files under `logs/`.
- **Small, dependency-light codebase** (~4 Python files).

---

## Project structure

| File / directory | Purpose |
| --- | --- |
| `bigram.py` | Baseline bigram language model. Each token predicts the next token from a lookup table. |
| `gpt.py` | Full decoder-only Transformer, training loop, evaluation, and generation. |
| `visuals.py` | Instrumentation and plotting helpers used by `gpt.py`. |
| `logger.py` | Shared logger that writes to `logs/log_YYYY-MM-DD.log`. |
| `artifacts/data/input.txt` | Training corpus (~1.12M characters of Shakespeare). |
| `artifacts/data/more.txt` | Additional Shakespeare text (not used by the current scripts). |
| `artifacts/visuals/` | Generated plots from the latest training run. |
| `logs/` | Training logs, one file per day. |
| `requirements.txt` | Python dependencies. |

---

## Quick start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run either model from the project root
python bigram.py
python gpt.py
```

Run the scripts **from the `Tiny-GPT` directory**, because the data and output paths are relative to it.

`gpt.py` automatically uses CUDA when it is available:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

---

## Dataset and tokenization

The corpus is a single text file containing Shakespeare plays. Both scripts read `artifacts/data/input.txt`, build a vocabulary from the characters it contains, and use the same character-level encode/decode scheme.

| Property | Value |
| --- | --- |
| Corpus file | `artifacts/data/input.txt` |
| Characters | 1,115,393 |
| Unique characters (vocab size) | 65 |
| Token type | Character |
| Train / validation split | 90% / 10% |
| Batch size (GPT) | 64 |
| Context length (GPT) | 256 tokens |

```python
chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}   # char → int
itos = {i: ch for i, ch in enumerate(chars)}   # int → char

encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
```

### Data pipeline

```mermaid
flowchart LR
    A["artifacts/data/input.txt<br/>1.12M characters"] --> B["Build vocabulary<br/>65 unique chars"]
    B --> C["encode()<br/>char → integer"]
    C --> D["torch tensor of token IDs"]
    D --> E["90% / 10% split"]
    E --> F["train_data"]
    E --> G["val_data"]
    F --> H["get_batch('train')<br/>random windows of 256"]
    G --> I["get_batch('val')<br/>random windows of 256"]
    H --> J["x: tokens 0..T-1<br/>y: tokens 1..T"]
    I --> J
```

Each training example is a random contiguous window. The input `x` and target `y` are the same window shifted by one character, so the model learns to predict the next character at every position.

---

## Model architecture

The GPT model is a decoder-only Transformer with 6 layers, 6 attention heads per layer, and 384-dimensional embeddings.

```mermaid
flowchart TD
    IN["Input token IDs<br/>shape B × T"] --> TE["Token embedding<br/>65 → 384"]
    IN --> PE["Position embedding<br/>T → 384"]
    TE --> ADD(("+"))
    PE --> ADD
    ADD --> BLOCKS["6 × Transformer Block"]
    BLOCKS --> LNF["Final LayerNorm"]
    LNF --> HEAD["LM head<br/>384 → 65"]
    HEAD --> LOGITS["Logits<br/>B × T × 65"]
    LOGITS --> LOSS["Cross-entropy loss<br/>(training)"]
    LOGITS --> GEN["Softmax + multinomial<br/>(generation)"]
```

### Inside a Transformer block

```mermaid
flowchart LR
    X["x"] --> LN1["LayerNorm"]
    LN1 --> MHA["Multi-head self-attention<br/>6 heads × 64 dims"]
    MHA --> R1(("+ residual"))
    X --> R1
    R1 --> LN2["LayerNorm"]
    LN2 --> FF["Feed forward<br/>384 → 1536 → 384<br/>ReLU"]
    FF --> R2(("+ residual"))
    R1 --> R2
    R2 --> OUT["x out"]
```

### Causal self-attention

Each head projects the input into queries, keys, and values. Attention scores are scaled, masked so a token cannot attend to the future, and normalized with softmax:

```text
Attention(Q, K, V) = softmax( QKᵀ / √d_k + M ) V
```

`M` is the lower-triangular causal mask. The masked weights are then used to take a weighted sum of the value vectors. The outputs of all heads are concatenated and projected back to the embedding dimension.

### Tensor shapes at each stage (GPT)

| Stage | Shape |
| --- | --- |
| Input token IDs | `(64, 256)` |
| Token embeddings | `(64, 256, 384)` |
| Position embeddings | `(256, 384)`, broadcast over the batch |
| After 6 Transformer blocks | `(64, 256, 384)` |
| Logits | `(64, 256, 65)` |
| Loss | scalar |

### Key classes in `gpt.py`

| Class | Responsibility |
| --- | --- |
| `Head` | One causal self-attention head: Q/K/V projections, masking, softmax, dropout. |
| `MultiHeadAttention` | Runs several heads in parallel and projects their concatenated output. |
| `FeedForward` | Position-wise MLP with a 4× expansion and ReLU. |
| `Block` | Pre-LayerNorm Transformer block: attention + feed-forward, both with residuals. |
| `GPTLanguageModel` | Embeddings, stack of blocks, final LayerNorm, LM head, loss, and generation. |

---

## Hyperparameters

| Parameter | Bigram (`bigram.py`) | GPT (`gpt.py`) |
| --- | --- | --- |
| `batch_size` | 32 | 64 |
| `block_size` (context) | 8 | 256 |
| `n_embed` | 65 (lookup table) | 384 |
| `n_head` | — | 6 |
| `n_layer` | — | 6 |
| `dropout` | — | 0.2 |
| `max_iters` | 3,000 | 2,000 |
| `eval_interval` | 300 | 500 |
| `eval_iters` | 200 | 200 |
| `learning_rate` | 1e-2 | 3e-4 |
| Optimizer | AdamW | AdamW |
| Parameters | 4,225 | 10.79M |

---

## Training loop

```mermaid
flowchart TD
    START(["Start"]) --> EVAL{"iter % 500 == 0<br/>or iter == 1999?"}
    EVAL -- yes --> EST["estimate_loss()<br/>200 batches on train and val"]
    EST --> REC["record_eval()<br/>plot loss + gradients"]
    EVAL -- no --> BATCH
    REC --> BATCH["get_batch('train')"]
    BATCH --> FWD["Forward pass<br/>logits, loss"]
    FWD --> ZERO["optimizer.zero_grad()"]
    ZERO --> BACK["loss.backward()"]
    BACK --> RN["record_step()<br/>total + per-group grad norms"]
    RN --> STEP["optimizer.step()"]
    STEP --> LAST{"iter < 2000?"}
    LAST -- yes --> EVAL
    LAST -- no --> FINAL["Final attention maps,<br/>parameter and embedding plots"]
    FINAL --> SAMPLE["Generate 500 characters"]
    SAMPLE --> END(["Done"])
```

Every 500 steps (and on the final step), the model switches to eval mode and estimates loss over 200 random batches for both splits. Training loss and gradient norms are recorded every step, which makes it possible to inspect instability without slowing training down significantly.

---

## Visualizations

`gpt.py` produces the following plots in `artifacts/visuals/`. They are refreshed periodically during training and regenerated at the end.

| Plot | File | What it shows |
| --- | --- | --- |
| Character distribution | [`data_character_distribution.png`](artifacts/visuals/data_character_distribution.png) | Frequency of each character in the corpus (log scale). |
| Loss curves | [`loss_curves.png`](artifacts/visuals/loss_curves.png) | Per-step training loss (raw + smoothed) and periodic train/val estimates. |
| Gradient diagnostics | [`gradient_norms.png`](artifacts/visuals/gradient_norms.png) | Total gradient norm over time and per-parameter-group norms. |
| Attention maps | [`attention_maps.png`](artifacts/visuals/attention_maps.png) | Causal attention matrices for every layer and head (first sample, 64 tokens). |
| Parameter distributions | [`parameter_distributions.png`](artifacts/visuals/parameter_distributions.png) | Histograms of learned weights grouped by layer type. |
| Token embeddings | [`token_embeddings_pca.png`](artifacts/visuals/token_embeddings_pca.png) | 2D PCA projection of the token embedding table. |

### Loss curves

![Training and validation loss curves](artifacts/visuals/loss_curves.png)

### Causal attention maps

![Attention maps for every layer and head](artifacts/visuals/attention_maps.png)

---

## Results

Logged values from the latest full GPT run (`logs/log_2026-12-09.log`):

| Step | Train loss | Validation loss |
| ---: | ---: | ---: |
| 0 | 4.2227 | 4.2305 |
| 500 | 1.7627 | 1.9179 |
| 1,000 | 1.3960 | 1.6143 |
| 1,500 | 1.2663 | 1.5316 |
| 1,999 | 1.1829 | 1.5016 |

The bigram baseline plateaus much earlier, around **2.47 train / 2.49 validation loss**, because it can only model one-character context. The GPT's lower loss reflects its 256-token context and attention mechanism. These losses are not directly comparable as model quality metrics across different tokenizers/tasks — they are useful here as a progress signal.

---

## Outputs

| Output | Location |
| --- | --- |
| Console / file logs | `logs/log_YYYY-MM-DD.log` |
| Generated visualizations | `artifacts/visuals/*.png` |
| Generated text | Logged at the end of each script (500 characters) |
| Model weights | Not saved — each run trains from scratch |

The scripts are intentionally self-contained and do **not** write checkpoints. If you need one, add `torch.save(model.state_dict(), "artifacts/model.pt")` at the end of training.

---

## Requirements

| Package | Role |
| --- | --- |
| `torch` | Tensors, autograd, model layers, optimization. |
| `numpy` | Numerics for plotting and gradient statistics. |
| `matplotlib` | All visualizations (uses the non-interactive `Agg` backend). |
| `pandas` | Listed as a dependency; not currently imported. |
| `seaborn` | Listed as a dependency; not currently imported. |

Python 3.10+ is recommended (the included environment uses Python 3.12).

```bash
pip install -r requirements.txt
```

---

## Known limitations and next steps

- **No checkpointing:** training always starts from scratch.
- **Character-level only:** no BPE or subword tokenizer.
- **Single-file scripts:** hyperparameters are module-level constants rather than a config object.
- **Fixed corpus path:** scripts expect `artifacts/data/input.txt` relative to the working directory.
- **Basic generation:** sampling uses plain multinomial sampling — no temperature, top-k, or top-p controls.
- **Natural extensions:** weight tying, learning-rate warmup/cosine decay, gradient clipping, checkpoint save/load, a `config` dataclass, and an interactive generation prompt.

---

## Acknowledgements

The architecture follows the original GPT design (decoder-only Transformer with causal self-attention) and is written in the spirit of minimal, educational from-scratch implementations. The Shakespeare corpus is the commonly used `tiny_shakespeare` dataset.
