# src/attention.py
# Module 2: From-scratch scaled dot-product self-attention on mRNA nucleotide sequences,
# verified with both NumPy and PyTorch plus an optional multi-head extension (FR-2.1 to FR-2.5).

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent

np.random.seed(42)

VOCAB = ["A", "C", "G", "U"]
EMBED_DIM = 8

# Toy learnable embedding table: one 8-D vector per mRNA nucleotide
embedding_table = {base: np.random.randn(EMBED_DIM) for base in VOCAB}


def encode_sequence(sequence: str) -> np.ndarray:
    """
    Validate an mRNA sequence string (characters A, C, G, U only) and return
    a (seq_len, embed_dim) embedding matrix (FR-2.1, FR-2.2).
    """
    if not isinstance(sequence, str) or len(sequence.strip()) == 0:
        raise ValueError("Sequence must be a non-empty string.")

    seq = sequence.strip().upper()
    invalid = [ch for ch in seq if ch not in VOCAB]
    if invalid:
        raise ValueError(
            f"Invalid nucleotide character(s) found: {sorted(set(invalid))}. "
            f"Only {VOCAB} are allowed."
        )

    if len(seq) > 50:
        raise ValueError(f"Sequence length {len(seq)} exceeds maximum allowed length of 50.")

    return np.stack([embedding_table[base] for base in seq])


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def _init_projection_weights(embed_dim: int, d_k: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    W_q = rng.normal(0.0, 0.3, size=(embed_dim, d_k))
    W_k = rng.normal(0.0, 0.3, size=(embed_dim, d_k))
    W_v = rng.normal(0.0, 0.3, size=(embed_dim, d_k))
    return W_q, W_k, W_v


def self_attention(X: np.ndarray, d_k: int = EMBED_DIM, seed: int = 42):
    """
    NumPy implementation of Attention(Q, K, V) = softmax((Q @ K.T) / sqrt(d_k)) @ V (FR-2.3, FR-2.4).
    Returns: (attention_weights [seq_len, seq_len], output [seq_len, d_k]).
    """
    seq_len, embed_dim = X.shape
    W_q, W_k, W_v = _init_projection_weights(embed_dim, d_k, seed=seed)

    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v

    scores = (Q @ K.T) / np.sqrt(d_k)
    attention_weights = softmax(scores)
    output = attention_weights @ V

    assert np.allclose(attention_weights.sum(axis=1), 1.0), "Softmax rows must sum to 1.0"
    return attention_weights, output


def self_attention_torch(X: np.ndarray, d_k: int = EMBED_DIM, seed: int = 42):
    """
    PyTorch tensor cross-check of the same scaled dot-product self-attention formula.
    """
    import torch

    seq_len, embed_dim = X.shape
    W_q, W_k, W_v = _init_projection_weights(embed_dim, d_k, seed=seed)

    X_t = torch.tensor(X, dtype=torch.float64)
    Q = X_t @ torch.tensor(W_q, dtype=torch.float64)
    K = X_t @ torch.tensor(W_k, dtype=torch.float64)
    V = X_t @ torch.tensor(W_v, dtype=torch.float64)

    scores = (Q @ K.T) / np.sqrt(d_k)
    attention_weights = torch.softmax(scores, dim=-1)
    output = attention_weights @ V
    return attention_weights.numpy(), output.numpy()


def multi_head_attention(X: np.ndarray, num_heads: int = 2):
    """Optional bonus: run multiple independent Q/K/V heads and concatenate outputs."""
    d_k = X.shape[1] // num_heads
    head_weights = []
    head_outputs = []
    for h in range(num_heads):
        w, out = self_attention(X, d_k=d_k, seed=42 + h)
        head_weights.append(w)
        head_outputs.append(out)
    combined_output = np.concatenate(head_outputs, axis=-1)
    return head_weights, combined_output


def plot_attention(attention_weights: np.ndarray, sequence: str, save_path):
    """Save attention_weights as a labeled heatmap image (FR-2.5)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{i}:{b}" for i, b in enumerate(sequence)]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(attention_weights, cmap="viridis")
    ax.set_xticks(range(len(sequence)))
    ax.set_yticks(range(len(sequence)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Attending TO position (Key)")
    ax.set_ylabel("Attending FROM position (Query)")
    ax.set_title("mRNA Sequence Self-Attention Weights")
    fig.colorbar(im, label="Attention Weight")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)




def sinusoidal_positional_encoding(seq_len: int, embed_dim: int = EMBED_DIM) -> np.ndarray:
    """Bonus: Standard Transformer sinusoidal positional encodings."""
    positions = np.arange(seq_len)[:, np.newaxis]
    div_terms = np.exp(np.arange(0, embed_dim, 2) * (-np.log(10000.0) / embed_dim))
    pe = np.zeros((seq_len, embed_dim), dtype=float)
    pe[:, 0::2] = np.sin(positions * div_terms)
    pe[:, 1::2] = np.cos(positions * div_terms)
    return pe


def plot_positional_comparison(sequence: str, save_path):
    """Bonus: Side-by-side heatmap comparing self-attention without vs. with positional encoding."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    X_base = encode_sequence(sequence)
    w_base, _ = self_attention(X_base)

    X_pos = X_base + 0.5 * sinusoidal_positional_encoding(len(sequence), X_base.shape[1])
    w_pos, _ = self_attention(X_pos)

    labels = [f"{i}:{b}" for i, b in enumerate(sequence)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, mat, title in zip(
        axes,
        [w_base, w_pos],
        ["Without Positional Encoding (Repeating Bands)", "With Sinusoidal Positional Encoding"],
    ):
        im = ax.imshow(mat, cmap="viridis")
        ax.set_xticks(range(len(sequence)))
        ax.set_yticks(range(len(sequence)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("Key Position")
        ax.set_ylabel("Query Position")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return w_base, w_pos


def run_module_2(sequence: str = "AUGCGAUUACCGUAUGCC", out_dir=None):
    if len(sequence) < 5 or len(sequence) > 50:
        raise ValueError("Sample mRNA sequence must be between 5 and 50 bases.")

    output_root = Path(out_dir) if out_dir is not None else ROOT_DIR / "outputs"
    X = encode_sequence(sequence)
    weights, output = self_attention(X)
    head_weights, mh_out = multi_head_attention(X, num_heads=2)

    # Cross-check against PyTorch implementation if torch is installed
    try:
        t_weights, t_output = self_attention_torch(X)
        assert np.allclose(weights, t_weights), "NumPy and PyTorch attention weights differ!"
        assert np.allclose(output, t_output), "NumPy and PyTorch attention outputs differ!"
        torch_verified = True
    except ImportError:
        torch_verified = False

    print(f"Sequence: {sequence} (length={len(sequence)})")
    print("Encoded shape:", X.shape)
    print("Attention weights shape:", weights.shape)
    print("Softmax row sums close to 1.0:", np.allclose(weights.sum(axis=1), 1.0))
    print("PyTorch cross-check matched:", torch_verified)
    print("Multi-head output shape:", mh_out.shape)

    heatmap_path = output_root / "figures" / "attention_heatmap.png"
    plot_attention(weights, sequence, heatmap_path)

    # Save weights & sequence so dashboard.py loads real Module 2 output (FR-5.2)
    np.savez(
        output_root / "attention_data.npz",
        weights=weights,
        sequence=np.array(sequence),
    )
    pos_path = output_root / "figures" / "attention_pos_comparison.png"
    plot_positional_comparison(sequence, pos_path)
    print("Saved heatmap to", heatmap_path)
    print("Saved positional encoding comparison to", pos_path)
    return weights, output


if __name__ == "__main__":
    run_module_2()
