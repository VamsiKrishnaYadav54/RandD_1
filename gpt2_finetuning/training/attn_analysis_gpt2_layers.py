import os, sys, torch, numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM


# ---------- helpers ----------

def decode_tokens(tokenizer, input_ids_1d):
    return tokenizer.convert_ids_to_tokens(input_ids_1d.tolist())

def find_query_digit_pos(tokens):
    """
    Find the position of the digit token in 'count 0s' / 'count 1s' in the prompt.
    Looks for pattern: 'Ġcount', then 'Ġ<digit>'.
    """
    for i in range(len(tokens) - 2):
        if tokens[i] == "Ġcount":
            j = i + 1
            tok = tokens[j]
            if tok.startswith("Ġ") and tok[1:].isdigit():
                return j
    return None

def classify_positions(tokens, target_digit_str):
    """
    Classify each token index into 3 categories:
      0: target digit tokens (e.g. 'Ġ0' for count 0s)
      1: other digit tokens ('Ġ1' if target is 'Ġ0', etc.)
      2: everything else
    Returns an array of shape [T] with values in {0,1,2}.
    """
    T = len(tokens)
    cats = np.full(T, 2, dtype=int)  # default 'other'
    # target digit
    for i, t in enumerate(tokens):
        if t == target_digit_str:
            cats[i] = 0
    # other digit ('Ġ0' vs 'Ġ1')
    if target_digit_str == "Ġ0":
        other_str = "Ġ1"
    else:
        other_str = "Ġ0"
    for i, t in enumerate(tokens):
        if t == other_str:
            cats[i] = 1
    return cats

def plot_querydigit_layer_bars(attn_layer, tokens, query_pos, cats, out_path):
    """
    attn_layer: [H, T, T]
    tokens: list[str]
    query_pos: int
    cats: array[T] with values {0,1,2}
    Makes 3 bars: sum attention to each category, normalized to 1.
    """
    H, T, _ = attn_layer.shape
    mean_row = attn_layer.mean(dim=0)[query_pos].cpu().numpy()  # [T]

    # total mass per category
    sums = np.zeros(3, dtype=float)
    for i in range(T):
        c = cats[i]
        sums[c] += mean_row[i]
    total = sums.sum()
    if total > 0:
        frac = sums / total
    else:
        frac = sums

    labels = ["target_digit", "other_digit", "other_tokens"]
    colors = ["tab:blue", "tab:orange", "tab:gray"]

    plt.figure(figsize=(4, 4))
    xs = np.arange(3)
    plt.bar(xs, frac, color=colors)
    plt.xticks(xs, labels, rotation=20)
    plt.ylim(0.0, 1.0)
    plt.ylabel("attention mass fraction")
    plt.title(f"query pos={query_pos}")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")

    return frac  # return fractions for this layer


def plot_layerwise_summary(fracs_per_layer, out_path, tag):
    """
    fracs_per_layer: list over layers of 3-element arrays [target, other_digit, other_tokens]
    Plots layer index on x, 3 colored lines on y.
    """
    fracs = np.stack(fracs_per_layer, axis=0)  # [L, 3]
    L = fracs.shape[0]
    xs = np.arange(L)

    plt.figure(figsize=(7, 4))
    plt.plot(xs, fracs[:, 0], "-o", color="tab:blue", label="target_digit")
    plt.plot(xs, fracs[:, 1], "-o", color="tab:orange", label="other_digit")
    plt.plot(xs, fracs[:, 2], "-o", color="tab:gray", label="other_tokens")
    plt.xlabel("layer index")
    plt.ylabel("attention mass fraction")
    plt.title(f"Query-digit attention by category vs layer ({tag})")
    plt.grid(alpha=0.3)
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()
    print(f"Saved {out_path}")


def run_analysis(model, tokenizer, prompt, tag, out_root, device, target_digit_str):
    """
    prompt: full prompt string
    tag: 'count0s' or 'count1s'
    target_digit_str: 'Ġ0' or 'Ġ1'
    """
    enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)       # [1, T]
    attention_mask = enc["attention_mask"].to(device)
    T = input_ids.shape[1]

    model.eval()
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            use_cache=False,
        )

    attn_layers = out.attentions  # list length = n_layer, each [B, H, T, T]
    if attn_layers is None:
        raise RuntimeError("Model did not return attentions")

    n_layer = len(attn_layers)
    print(f"{tag}: prompt length tokens = {T}, n_layer = {n_layer}")

    tokens = decode_tokens(tokenizer, input_ids[0].cpu())
    query_pos = find_query_digit_pos(tokens)
    if query_pos is None:
        print(f"[WARN] Could not find query digit after 'Ġcount' for tag={tag}")
        return

    print(f"{tag}: query digit token={tokens[query_pos]!r} at pos {query_pos}")

    cats = classify_positions(tokens, target_digit_str)  # [T]

    base_dir = os.path.join(out_root, tag)
    os.makedirs(base_dir, exist_ok=True)

    fracs_all_layers = []

    for li, layer_attn in enumerate(attn_layers):
        attn = layer_attn[0]  # [H, T, T] for this layer

        # Per-layer 3-bar plot
        out_bar = os.path.join(base_dir, f"layer{li:02d}_querydigit_cats.png")
        frac = plot_querydigit_layer_bars(attn, tokens, query_pos, cats, out_bar)
        fracs_all_layers.append(frac)

    # Layer-wise summary line plot
    summary_path = os.path.join(base_dir, f"querydigit_cats_vs_layer.png")
    plot_layerwise_summary(fracs_all_layers, summary_path, tag)


def main():
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/checkpoints/gpt2/checkpoint-117000"
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    # your two prompts (correct 0s, wrong 1s)
    ex_correct_prompt = (
        "sequence: 1 1 0 0 1 0 1 1 1 1 0 1 0 0 1 1 1 1 1 1 1 1 0 1 0 0 0 0 1 0 0 0 1 1 0 0 1 0 0 0 0 0 0 1 0 1 1 1 0 0 1 0 1 1 0 1 1 1 1 1 1 1 1 1 0 0 0 0 0 1 1 1 1 1 1 0 0 0 1 1 0 0 0 1 1 0 0 0 0 0 1 1 1 0 0 1 1 1 0 0 0 0 0 0 1 1 0 0 0 1 1 0 0 1 1 0 1 0 1 0 1 1 1 1 1 1 0 1 1 0 1 1 1 1 1 1 0 0 0 1 0 1 0 0 1 1 0 1 1 0 1 0 1 0 1 1 1 1 1 0 1 1 0 1 1 0 1 1 1 1 0 1 0 1 1 1 0 1 1 0 0 1 0 0 1 1 0 0 0 1 1 0 1 0 0 1 0 0 0 0 0 0 1 1 1 0 0 1 1 1 1 1 0 1 0 1 0 1 1 0 1 0 0 1 1 1 1 1 1 1 0 1 1 0 0 1 1 1 0 1 1 1 1 0 1 1 0 0 1 1 1 1 1 0 0 1 1 1 0 0 1 0 0 0 0 1 0 1 0 0 1 1 0 0 0 1 1 1 0 0 0 0 0 1 0 0 1 0 0 1 1 1 1 1 0 1 0 1 0 0 1 1 1 0 0 1 0 1 0 0 1 0 0 1 0 1 0 1 0 1 1 1 0 0 0 1 1 0 0 1 0 1 0 0 1 1 0 1 1 1 0 1 0 0 1 | query: count 0s | answer:"
    )
    ex_wrong_prompt = (
        "sequence: 1 1 0 0 1 0 1 1 1 1 0 1 0 0 1 1 1 1 1 1 1 1 0 1 0 0 0 0 1 0 0 0 1 1 0 0 1 0 0 0 0 0 0 1 0 1 1 1 0 0 1 0 1 1 0 1 1 1 1 1 1 1 1 1 0 0 0 0 0 1 1 1 1 1 1 0 0 0 1 1 0 0 0 1 1 0 0 0 0 0 1 1 1 0 0 1 1 1 0 0 0 0 0 0 1 1 0 0 0 1 1 0 0 1 1 0 1 0 1 0 1 1 1 1 1 1 0 1 1 0 1 1 1 1 1 1 0 0 0 1 0 1 0 0 1 1 0 1 1 0 1 0 1 0 1 1 1 1 1 0 1 1 0 1 1 0 1 1 1 1 0 1 0 1 1 1 0 1 1 0 0 1 0 0 1 1 0 0 0 1 1 0 1 0 0 1 0 0 0 0 0 0 1 1 1 0 0 1 1 1 1 1 0 1 0 1 0 1 1 0 1 0 0 1 1 1 1 1 1 1 0 1 1 0 0 1 1 1 0 1 1 1 1 0 1 1 0 0 1 1 1 1 1 0 0 1 1 1 0 0 1 0 0 0 0 1 0 1 0 0 1 1 0 0 0 1 1 1 0 0 0 0 0 1 0 0 1 0 0 1 1 1 1 1 0 1 0 1 0 0 1 1 1 0 0 1 0 1 0 0 1 0 0 1 0 1 0 1 0 1 1 1 0 0 0 1 1 0 0 1 0 1 0 0 1 1 0 1 1 1 0 1 0 0 1 | query: count 1s | answer:"
    )

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir, local_files_only=True, attn_implementation="eager"
    )
    model.config.output_attentions = True
    model.config.use_cache = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Model on {device}, n_layer={model.config.n_layer}, n_head={model.config.n_head}")

    out_root = "analysis/gpt2_querydigit_cats"

    # correct count-0s example (target digit = 'Ġ0')
    run_analysis(model, tokenizer, ex_correct_prompt, tag="count0s",
                 out_root=out_root, device=device, target_digit_str="Ġ0")

    # wrong count-1s example (target digit = 'Ġ1')
    run_analysis(model, tokenizer, ex_wrong_prompt, tag="count1s",
                 out_root=out_root, device=device, target_digit_str="Ġ1")


if __name__ == "__main__":
    main()
