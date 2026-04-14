import os, sys, torch, numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import argrelextrema
from transformers import AutoModelForCausalLM


def load_wpe(ckpt_path, device="cpu"):
    """
    Load learned GPT-2 positional embeddings (wpe) from a checkpoint.
    Returns: numpy array W of shape [n_positions, d_model]
    """
    print(f"Loading GPT-2 model from {ckpt_path}")
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_path,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).to(device)
    # GPT-2 position embeddings live here:
    W = model.transformer.wpe.weight.detach().to("cpu").numpy()
    print("Loaded wpe with shape:", W.shape)
    return W


def pairwise_distances(W, metric="euclidean"):
    """
    W: [n_positions, d_model]
    metric: 'euclidean' or 'cosine'
    Returns D: [n_positions, n_positions]
    """
    Wc = W  # no centering for now

    if metric == "euclidean":
        # (x-y)^2 = ||x||^2 + ||y||^2 - 2 x·y
        G = Wc @ Wc.T                           # [n,n]
        n2 = np.sum(Wc * Wc, axis=1, keepdims=True)  # [n,1]
        D2 = n2 + n2.T - 2 * G
        D2[D2 < 0] = 0.0
        D = np.sqrt(D2)
        return D
    elif metric == "cosine":
        norms = np.linalg.norm(Wc, axis=1, keepdims=True) + 1e-12
        Wn = Wc / norms                         # [n,d]
        C = Wn @ Wn.T                           # cosine similarity
        D = 1.0 - C                             # cosine distance
        return D
    else:
        raise ValueError("metric must be 'euclidean' or 'cosine'")


def plot_heatmap(D, out_path, title):
    """
    D: [n_positions, n_positions] distance matrix
    """
    plt.figure(figsize=(7, 6))
    sns.heatmap(D, cmap="magma", square=False)
    plt.title(title)
    plt.xlabel("position j")
    plt.ylabel("position i")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved heatmap to {out_path}")


def plot_distance_from_ref(D, ref_idx, out_path, title):
    """
    Plot distance from one reference position to all positions,
    marking local maxima.
    """
    dist_from_ref = D[ref_idx, :]              # [n]
    # local maxima indices (strict)
    local_maxima_indices = argrelextrema(dist_from_ref, np.greater)[0]

    plt.figure(figsize=(8, 4))
    plt.plot(dist_from_ref, label=f"distance from pos {ref_idx}")
    if len(local_maxima_indices) > 0:
        plt.scatter(local_maxima_indices,
                    dist_from_ref[local_maxima_indices],
                    color="red", s=15, zorder=5, label="local maxima")
    plt.title(title)
    plt.xlabel("position")
    plt.ylabel("distance")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()
    print(f"Saved distance curve to {out_path}")


def main():
    """
    Usage:
      python training/gpt2_positional_distance.py \
          <ckpt_dir> <metric> <max_len>

    Defaults:
      ckpt_dir = outputs/runs/checkpoints/gpt2/checkpoint-117000
      metric   = euclidean
      max_len  = 512
    """
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/checkpoints/gpt2/checkpoint-117000"
    metric   = sys.argv[2] if len(sys.argv) > 2 else "euclidean"  # or "cosine"
    max_len  = int(sys.argv[3]) if len(sys.argv) > 3 else 512

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Config: metric={metric}, max_len={max_len}")

    # 1) load learned GPT-2 positional embeddings
    W_full = load_wpe(ckpt_dir, device=device)    # [n_positions, d_model]
    n_positions, d_model = W_full.shape
    if max_len > n_positions:
        print(f"[WARN] requested max_len={max_len} > available n_positions={n_positions}, clamping.")
        max_len = n_positions

    W = W_full[:max_len]                          # [max_len, d_model]
    print("Using W subset of shape:", W.shape)

    # 2) compute pairwise distances
    D = pairwise_distances(W, metric=metric)
    print("Distance matrix shape:", D.shape,
          "min:", float(D.min()), "max:", float(D.max()))

    # 3) plotting
    out_dir = "analysis/gpt2_positional"
    os.makedirs(out_dir, exist_ok=True)

    heat_title = f"GPT-2 positional distances ({metric}), max_len={max_len}"
    heat_path  = os.path.join(out_dir, f"gpt2_pos_dist_{metric}_L{max_len}.png")
    plot_heatmap(D, heat_path, heat_title)

    ref_idx = 0   # first position
    curve_title = f"Distance from position {ref_idx} ({metric}), max_len={max_len}"
    curve_path  = os.path.join(out_dir, f"gpt2_pos_dist_from0_{metric}_L{max_len}.png")
    plot_distance_from_ref(D, ref_idx, curve_path, curve_title)


if __name__ == "__main__":
    main()
