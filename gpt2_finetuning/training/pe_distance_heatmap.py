import os, sys, torch, numpy as np
import matplotlib.pyplot as plt

def load_wpe(ckpt_path, device="cpu"):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(ckpt_path, local_files_only=True).to(device)
    # GPT‑2 position embeddings live here:
    W = model.transformer.wpe.weight.detach().to("cpu").numpy()  # shape (n_positions, d_model)
    return W

def pairwise_distances(W, metric="euclidean"):
    # Center per-dimension for nicer geometry (optional)
    # Wc = W - W.mean(axis=0, keepdims=True)
    Wc = W 

    if metric == "euclidean":
        # Efficient cdist via (x−y)^2 = ||x||^2 + ||y||^2 − 2 x·y
        G = Wc @ Wc.T
        n2 = np.sum(Wc * Wc, axis=1, keepdims=True)
        D2 = n2 + n2.T - 2 * G
        D2[D2 < 0] = 0  # numeric clamp
        D = np.sqrt(D2, dtype=np.float64)
        return D
    elif metric == "cosine":
        # 1 − cosine similarity
        norms = np.linalg.norm(Wc, axis=1, keepdims=True) + 1e-12
        Wn = Wc / norms
        C = Wn @ Wn.T
        D = 1.0 - C
        return D
    else:
        raise ValueError("metric must be 'euclidean' or 'cosine'")

def plot_heatmap(D, out_path, title):
    plt.figure(figsize=(6,5))
    im = plt.imshow(D, cmap="magma", aspect="auto", interpolation="nearest")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title)
    plt.xlabel("position j")
    plt.ylabel("position i")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved heatmap to {out_path}")

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/checkpoints/llama32-3b/checkpoint-60000"
    out = sys.argv[2] if len(sys.argv) > 2 else "outputs/runs/checkpoints/llama32-3b/pos_dist_llama.png"
    metric = sys.argv[3] if len(sys.argv) > 3 else "euclidean"  # or "cosine"

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    W = load_wpe(ckpt)
    print("W shape:", W.shape)

    D = pairwise_distances(W, metric=metric)
    print("D shape:", D.shape, "min/max:", D.min(), D.max())

    title = f"Llama 3.2 3B Positional embedding distances ({metric})"
    plot_heatmap(D, out, title)

    # Optional: plot distance vs |i−j| average profile
    n = D.shape[0]
    max_k = n - 1
    prof = np.zeros(max_k+1)
    cnt = np.zeros(max_k+1, dtype=int)
    for i in range(n):
        for j in range(n):
            k = abs(i - j)
            prof[k] += D[i, j]
            cnt[k] += 1
    prof = prof / np.maximum(cnt, 1)
    plt.figure(figsize=(6,3))
    plt.plot(np.arange(max_k+1), prof)
    plt.xlabel("|i - j|")
    plt.ylabel(f"avg distance ({metric})")
    plt.title("Llama 3.2 3B Average distance vs offset")
    plt.tight_layout()
    prof_out = os.path.splitext(out)[0] + "_profile.png"
    plt.savefig(prof_out, dpi=200)
    print(f"Saved profile to {prof_out}")

if __name__ == "__main__":
    main()
