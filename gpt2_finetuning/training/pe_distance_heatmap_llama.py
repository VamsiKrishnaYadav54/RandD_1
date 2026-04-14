import os, sys, torch, numpy as np
import math
import matplotlib.pyplot as plt

def _build_rope_cos_sin(seq_len, head_dim, theta=10000.0, device="cuda", dtype=torch.float32):
    # Build RoPE frequencies per standard formula
    # inv_freq shape: (head_dim/2,)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=dtype)  # (seq_len,)
    freqs = torch.einsum("i,j->ij", t, inv_freq)  # (seq_len, head_dim/2)
    # Expand to pairs (cos, sin) interleaved across last dim
    emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)
    cos = emb.cos()
    sin = emb.sin()
    # Add batch dim for consistency
    return cos.unsqueeze(0), sin.unsqueeze(0)  # (1, seq_len, head_dim)

def load_pe(ckpt_path, device="cuda", max_seq_len=1024):
    from transformers import AutoModelForCausalLM, AutoConfig

    config = AutoConfig.from_pretrained(ckpt_path, local_files_only=True)
    model_type = config.model_type.lower()
    model = AutoModelForCausalLM.from_pretrained(ckpt_path, local_files_only=True).to(device)

    if "gpt" in model_type or "gpt2" in model_type:
        W = model.transformer.wpe.weight.detach().to("cpu").numpy()
        print(f"Extracted GPT-2 position embeddings: {W.shape}")
        return W

    if "llama" not in model_type:
        raise ValueError(f"Unsupported model_type: {model_type}")

    # Llama: locate RoPE in attention
    attn0 = model.model.layers[0].self_attn
    rope_module = None
    # Try several likely attribute names
    for name in ["rope", "rotary_emb", "rotary_embeddings", "rotary"]:
        if hasattr(attn0, name):
            rope_module = getattr(attn0, name)
            break

    head_dim = config.hidden_size // config.num_attention_heads

    if rope_module is not None:
        # Try to get cos,sin directly by calling rope on dummy inputs or via cached getters
        try:
            # Case A: module returns (cos, sin) when called
            position_ids = torch.arange(0, max_seq_len, device=device, dtype=torch.long).unsqueeze(0)
            dummy = torch.zeros(1, max_seq_len, head_dim, device=device, dtype=torch.float32)
            out = rope_module(dummy, position_ids)  # may return (cos, sin) or transformed dummy
            if isinstance(out, (tuple, list)) and len(out) == 2:
                cos, sin = out
            else:
                # Some impls return rotated tensor; try cached fields
                raise RuntimeError("rope(call) did not return (cos,sin)")
        except Exception:
            # Case B: cached cos/sin buffers
            cos, sin = None, None
            for cand in ["cos_cached", "cos", "cache_cos", "cached_cos"]:
                if hasattr(rope_module, cand):
                    cos = getattr(rope_module, cand)
                    break
            for cand in ["sin_cached", "sin", "cache_sin", "cached_sin"]:
                if hasattr(rope_module, cand):
                    sin = getattr(rope_module, cand)
                    break
            if (cos is None) or (sin is None) or (cos.shape[1] < max_seq_len):
                # Fallback: build analytically using config.rope_theta if present
                theta = getattr(config, "rope_theta", None)
                if theta is None:
                    # Llama3 config may store as 'rope_theta' or 'rope_scaling' dict; default 10000.0
                    theta = 10000.0
                cos, sin = _build_rope_cos_sin(max_seq_len, head_dim, theta=float(theta), device=device)

        cos_np = cos[0, :max_seq_len].detach().to("cpu").numpy()  # (seq_len, head_dim)
        sin_np = sin[0, :max_seq_len].detach().to("cpu").numpy()  # (seq_len, head_dim)
        W = np.concatenate([cos_np, sin_np], axis=1)
        print(f"Extracted Llama RoPE embeddings (via '{rope_module.__class__.__name__}'):", W.shape)
        return W

    # No rope module found; build analytically using config
    theta = getattr(config, "rope_theta", None)
    if theta is None:
        theta = 10000.0
    cos, sin = _build_rope_cos_sin(max_seq_len, head_dim, theta=float(theta), device=device)
    cos_np = cos[0].detach().to("cpu").numpy()
    sin_np = sin[0].detach().to("cpu").numpy()
    W = np.concatenate([cos_np, sin_np], axis=1)
    print(f"Constructed Llama RoPE embeddings analytically: {W.shape}")
    return W

def pairwise_distances(W, metric="euclidean"):
    Wc = W
    if metric == "euclidean":
        G = Wc @ Wc.T
        n2 = np.sum(Wc * Wc, axis=1, keepdims=True)
        D2 = n2 + n2.T - 2 * G
        D2[D2 < 0] = 0
        return np.sqrt(D2)
    elif metric == "cosine":
        norms = np.linalg.norm(Wc, axis=1, keepdims=True) + 1e-12
        Wn = Wc / norms
        C = Wn @ Wn.T
        return 1.0 - C
    else:
        raise ValueError("metric must be 'euclidean' or 'cosine'")

def plot_heatmap(D, out_path, title):
    plt.figure(figsize=(7,6))
    im = plt.imshow(D, cmap="magma", aspect="auto", interpolation="nearest")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title, fontsize=12)
    plt.xlabel("position j"); plt.ylabel("position i")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved heatmap to {out_path}")

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/checkpoints/llama32-3b/checkpoint-60000"
    out = sys.argv[2] if len(sys.argv) > 2 else "outputs/runs/checkpoints/llama32-3b/pos_dist_llama.png"
    metric = sys.argv[3] if len(sys.argv) > 3 else "euclidean"

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    W = load_pe(ckpt, device=device, max_seq_len=1024)
    print("W shape:", W.shape)

    D = pairwise_distances(W, metric=metric)
    print("D shape:", D.shape, "min/max:", D.min(), D.max())

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(ckpt, local_files_only=True)
    model_name = config.model_type.upper()

    title = f"{model_name} Positional Embedding Distances ({metric})"
    plot_heatmap(D, out, title)

    # Average |i-j| profile
    n = D.shape[0]; max_k = n-1
    prof = np.zeros(max_k+1); cnt = np.zeros(max_k+1, dtype=int)
    for i in range(n):
        for j in range(n):
            k = abs(i-j); prof[k] += D[i,j]; cnt[k] += 1
    prof = prof / np.maximum(cnt, 1)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7,4))
    plt.plot(np.arange(max_k+1), prof, linewidth=1.5)
    plt.xlabel("|i - j|"); plt.ylabel(f"avg distance ({metric})")
    plt.title(f"{model_name} Average Distance vs Offset"); plt.grid(alpha=0.3)
    plt.tight_layout()
    prof_out = os.path.splitext(out)[0] + "_profile.png"
    plt.savefig(prof_out, dpi=200); plt.close()
    print(f"Saved profile to {prof_out}")

if __name__ == "__main__":
    main()
