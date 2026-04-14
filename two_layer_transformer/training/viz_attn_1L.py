import os, sys, torch, numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM


def build_prompt(seq_tokens, query, tokenizer):
    # Match your test format: "sequence: ... | query: count Xs | answer:"
    seq_str = " ".join(seq_tokens)
    prompt = f"sequence: {seq_str} | query: {query} | answer:"
    enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    return prompt, enc


def plot_attn(attn, tokens, title, out_path, highlight_col=None):
    """
    attn: Tensor [num_heads, T, T] (single-layer, single-example)
    tokens: list of token strings for labeling (optional)
    highlight_col: int or None; overlays a vertical line at the query position (e.g., last prompt token)
    """
    H, T, _ = attn.shape
    cols = int(np.ceil(np.sqrt(H)))
    rows = int(np.ceil(H / cols))

    plt.figure(figsize=(3*cols, 3*rows))
    for h in range(H):
        ax = plt.subplot(rows, cols, h+1)
        # OLD: per-head vmax for relative contrast
        im = ax.imshow(attn[h].cpu().numpy(), vmin=0.0, vmax=attn[h].max().item(), cmap="magma", aspect="auto")
        ax.set_title(f"head {h}", fontsize=10)
        ax.set_xlabel("key positions", fontsize=8)
        ax.set_ylabel("query positions", fontsize=8)
        if highlight_col is not None:
            pass
            # ax.axvline(highlight_col, color="cyan", linestyle="--", linewidth=1)
            # ax.axhline(highlight_col, color="cyan", linestyle="--", linewidth=1)
        if tokens is not None and T <= 80:
            ax.set_xticks(range(T))
            ax.set_yticks(range(T))
            ax.set_xticklabels(tokens, rotation=90, fontsize=6)
            ax.set_yticklabels(tokens, fontsize=6)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle(title, fontsize=12)
    plt.tight_layout(rect=[0,0,1,0.96])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=200)
    print(f"Saved {out_path}")
    plt.close()


# ADDED: single mean-over-heads map with masking and fixed scale
def plot_mean_attn(attn, attention_mask, title, out_path, tokens=None, highlight_col=None):
    """
    attn: Tensor [num_heads, T, T]
    attention_mask: Tensor [1, T] with 1 for valid tokens
    """
    H, T, _ = attn.shape
    mean_attn = attn.mean(dim=0).cpu().numpy()  # [T, T]

    # Build a causal/padding mask (valid keys per query)
    valid = attention_mask[0].cpu().numpy().astype(bool)  # [T]
    mask = np.zeros((T, T), dtype=bool)
    for q in range(T):
        # only allow keys <= q and valid
        mask[q, :q+1] = True
    mask = mask & valid[None, :]  # also mask padding keys

    # Set invalid cells to NaN for display
    mean_vis = mean_attn.copy()
    mean_vis[~mask] = np.nan

    plt.figure(figsize=(6, 5))
    im = plt.imshow(mean_vis, vmin=0.0, vmax=1.0, cmap="magma", aspect="auto")
    if highlight_col is not None:
        pass
        # plt.axvline(highlight_col, color="cyan", linestyle="--", linewidth=1)
        # plt.axhline(highlight_col, color="cyan", linestyle="--", linewidth=1)
    if tokens is not None and T <= 80:
        plt.xticks(range(T), tokens, rotation=90, fontsize=6)
        plt.yticks(range(T), tokens, fontsize=6)
    else:
        plt.xticks([]); plt.yticks([])
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title + " (mean over heads)")
    plt.xlabel("key positions"); plt.ylabel("query positions")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=220)
    print(f"Saved {out_path}")
    plt.close()


def decode_tokens(tokenizer, input_ids):
    toks = tokenizer.convert_ids_to_tokens(input_ids.tolist())
    return toks


def run_one(model, tokenizer, seq_tokens, query_text, tag, out_dir, device):
    prompt, enc = build_prompt(seq_tokens, query_text, tokenizer)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # Forward with attentions
    model.eval()
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True, use_cache=False)

    # GPT-2 returns a tuple of layer attentions; for 1-layer model, len=1
    # Each layer: [batch, num_heads, q_len, k_len]
    attn_layers = out.attentions
    if attn_layers is None or len(attn_layers) == 0:
        raise RuntimeError("Model did not return attentions; check config.output_attentions")
    assert len(attn_layers) == 1, f"Expected 1 layer, got {len(attn_layers)}"

    attn = attn_layers[0][0]               # [num_heads, T, T] for batch index 0
    toks = decode_tokens(tokenizer, input_ids[0].cpu())

    # Highlight the last prompt position (the final input token), which produces the next token
    highlight_col = input_ids.size(1) - 1

    # OLD: per-head grid (kept)
    title = f"{tag} | {query_text} | len={input_ids.size(1)}"
    out_path = os.path.join(out_dir, f"attn_{tag}_layer0.png")
    plot_attn(attn, toks, title, out_path, highlight_col=highlight_col)

    # ADDED: mean-over-heads single map
    mean_title = f"{tag} | {query_text} | len={input_ids.size(1)}"
    mean_out = os.path.join(out_dir, f"attn_mean_{tag}_layer0.png")
    plot_mean_attn(attn, attention_mask, mean_title, mean_out, tokens=toks, highlight_col=highlight_col)


def main():
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/gpt2-1L/checkpoint-69000"
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, local_files_only=True, attn_implementation="eager")
    # Ensure attention weights are returned
    model.config.output_attentions = True
    model.config.use_cache = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Model on {device}, n_layer={model.config.n_layer}, n_head={model.config.n_head}")

    out_dir = "outputs/runs/gpt2-1L"

    # Two samples you visualized
    seq7 = ["0"]*7
    run_one(model, tokenizer, seq7, "count 0s", tag="correct_zeros7", out_dir=out_dir, device=device)
    run_one(model, tokenizer, seq7, "count 1s", tag="error_ones7", out_dir=out_dir, device=device)

    prompt, enc = build_prompt(seq7, "count 0s", tokenizer)
    print("Prompt example:", prompt)
    print("Tokenized length:", enc["input_ids"].shape[1])


if __name__ == "__main__":
    main()
