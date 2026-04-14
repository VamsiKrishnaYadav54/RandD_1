# training/new-eval.py
import os, sys, json, re, math, csv, torch  # ADDED: csv
from collections import defaultdict          # ADDED: defaultdict
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
import wandb                                  # ADDED: wandb

# Training format mirrored here:
# inputs: [BOS?] + prompt + completion + [EOS?]
# labels: input_ids (pure CLM); pad masked with -100 for loss averaging

class PromptCompletionDataset(Dataset):
    def __init__(self, path):
        self.items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    self.items.append(o)
    def __len__(self): return len(self.items)
    def __getitem__(self, idx): return self.items[idx]

def collate_fn_clm(batch, tokenizer):
    input_ids_list, attn_list, labels_list = [], [], []
    max_len = 0

    # ADDED: model caps passed via tokenizer attrs (set in main)
    n_positions = getattr(tokenizer, "_n_positions_cap", 512)   # ADDED
    vocab_size  = getattr(tokenizer, "_vocab_size_cap", None)   # ADDED

    prompts, completions = [], []  # ADDED: carry raw strings for generation/metrics

    for ex in batch:
        prompt = ex["prompt"]
        completion = ex["completion"]
        prompts.append(prompt)         # ADDED
        completions.append(completion) # ADDED

        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        bos = tokenizer.bos_token_id
        eos = tokenizer.eos_token_id

        ids = []
        if bos is not None:
            ids.append(bos)
        ids.extend(p_ids)
        ids.extend(c_ids)
        if eos is not None:
            ids.append(eos)

        # ADDED: truncate to positional limit to avoid SDPA/casual mask OOB
        if len(ids) > n_positions:
            ids = ids[:n_positions]

        # ADDED: guard token id range
        if vocab_size is not None and ids:
            mx = max(ids); mn = min(ids)
            assert mn >= 0 and mx < vocab_size, f"token id out of range: min {mn}, max {mx}, vocab {vocab_size}"

        att = [1] * len(ids)
        labels = ids.copy()  # CLM

        max_len = max(max_len, len(ids))
        input_ids_list.append(ids)
        attn_list.append(att)
        labels_list.append(labels)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    def pad_to_len(x, val): return x + [val]*(max_len - len(x))

    input_ids = torch.tensor([pad_to_len(x, pad_id) for x in input_ids_list], dtype=torch.long)
    attention_mask = torch.tensor([pad_to_len(x, 0) for x in attn_list], dtype=torch.long)
    labels = torch.tensor([pad_to_len(x, -100) for x in labels_list], dtype=torch.long)  # mask pads only

    # ADDED: include prompts/completions for downstream accurate scoring and prompt-only generation
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompts": prompts,          # ADDED
        "completions": completions,  # ADDED
    }

def extract_number(text: str):
    m = re.search(r"(-?\d+)", text)
    return m.group(1) if m else None

def evaluate_model(model, tokenizer, dataloader, raw_items, device, out_dir, bin_width=10, wandb_run=None):  # ADDED: out_dir, bin_width, wandb_run
    model.eval()
    total_examples = 0
    exact_matches = 0
    total_loss = 0.0
    total_tokens = 0
    item_offset = 0

    # ADDED: read positional cap for generation safety
    n_positions = getattr(tokenizer, "_n_positions_cap", 512)  # ADDED

    # ADDED: per-example records for CSV
    per_example = []  # ADDED

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            prompts = batch.get("prompts")         # ADDED
            completions = batch.get("completions") # ADDED

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss

            # Count only supervised tokens (non -100) for perplexity averaging
            mask = (labels != -100)
            n_lbl = mask.sum().item()
            total_loss += loss.item() * max(n_lbl, 1)
            total_tokens += n_lbl

            B = input_ids.size(0)
            for row in range(B):
                item = raw_items[item_offset + row]

                # Re-tokenize prompt to find its boundary in the input prefix
                p_ids = tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
                bos = tokenizer.bos_token_id
                prompt_prefix_len = (1 if bos is not None else 0) + len(p_ids)

                # Actual non-padded length that was fed to the model for loss
                input_len = int((attention_mask[row] == 1).sum().item())

                # Bound by positional cap
                prompt_prefix_len = min(prompt_prefix_len, input_len, n_positions)  # ADDED
                headroom = max(0, n_positions - prompt_prefix_len)                  # ADDED
                if headroom <= 0:
                    # still count as evaluated example (cannot generate)
                    per_example.append({
                        "prompt_len": prompt_prefix_len,
                        "input_len": input_len,
                        "correct": 0
                    })  # ADDED
                    total_examples += 1
                    continue

                # Generate strictly from the prompt prefix only; cap new tokens
                gen = model.generate(
                    input_ids=input_ids[row:row+1, :prompt_prefix_len],
                    attention_mask=attention_mask[row:row+1, :prompt_prefix_len],
                    max_new_tokens=min(6, headroom),
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    do_sample=False,
                )

                # Extract only the newly generated tokens
                gen_suffix = gen[0][prompt_prefix_len:]
                pred_text = tokenizer.decode(gen_suffix, skip_special_tokens=False)
                pred_num = extract_number(pred_text)

                # Use dataset completion text for gold (matches training)
                true_comp = completions[row] if completions is not None else item.get("completion", "")
                true_num = extract_number(true_comp)

                correct = int(pred_num is not None and true_num is not None and pred_num == true_num)
                if correct:
                    exact_matches += 1
                total_examples += 1

                # ADDED: record per-example
                per_example.append({
                    "prompt_len": prompt_prefix_len,
                    "input_len": input_len,
                    "correct": correct
                })  # ADDED

            item_offset += B

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
    perplexity = math.exp(avg_loss) if math.isfinite(avg_loss) and avg_loss < 20 else float("inf")
    accuracy = exact_matches / total_examples if total_examples > 0 else 0.0

    print(f"Test samples: {total_examples}")
    print(f"Exact-prefix numeric accuracy: {exact_matches} / {total_examples} = {accuracy*100:.2f}%")
    print(f"Completion-token perplexity: {perplexity:.3f}")

    # ADDED: write per-example CSV
    detailed_csv = os.path.join(out_dir, "eval_detailed.csv")
    with open(detailed_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt_len", "input_len", "correct"])
        writer.writeheader()
        writer.writerows(per_example)
    print(f"Wrote per-example CSV: {detailed_csv}")

    # ADDED: bin summary by prompt_len
    bins = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in per_example:
        b = (r["prompt_len"] // bin_width) * bin_width
        bins[b]["n"] += 1
        bins[b]["correct"] += r["correct"]
    bin_rows = []
    for b in sorted(bins.keys()):
        n = bins[b]["n"]; c = bins[b]["correct"]
        acc = c / n if n > 0 else 0.0
        bin_rows.append({"bin_start": b, "bin_end": b + bin_width - 1, "n": n, "correct": c, "accuracy": acc})
    summary_csv = os.path.join(out_dir, f"eval_bins_w{bin_width}.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["bin_start", "bin_end", "n", "correct", "accuracy"])
        writer.writeheader()
        writer.writerows(bin_rows)
    print(f"Wrote bin summary CSV: {summary_csv}")

    # ADDED: optional W&B offline logging (table + scalars)
    if wandb_run is not None:
        wandb_run.log({
            "test_accuracy": accuracy,
            "test_perplexity": perplexity,
            "test_examples": total_examples,
            "bin_width": bin_width
        })
        if bin_rows:
            cols = list(bin_rows[0].keys())
            data = [[row[c] for c in cols] for row in bin_rows]
            wandb_run.log({"bins_table": wandb.Table(columns=cols, data=data)})

def main():
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/checkpoints/gpt2/checkpoint-117000"
    test_data_path = sys.argv[2] if len(sys.argv) > 2 else "data/test.jsonl"
    bin_width = int(sys.argv[3]) if len(sys.argv) > 3 else 10  # ADDED: choose 5 or 10 from CLI

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("WANDB_MODE", "offline")   # ADDED: offline by default
    os.environ.setdefault("WANDB_PROJECT", "counting")  # ADDED
    os.environ.setdefault("WANDB_DIR", os.path.join(os.getcwd(), "wandb"))  # ADDED

    print(f"Loading model/tokenizer from {ckpt_dir}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Ensure pad set for generation
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # ADDED: compute caps and stash on tokenizer for collate
    vocab_size = model.get_input_embeddings().num_embeddings
    n_positions = getattr(model.config, "n_positions", 1024)
    setattr(tokenizer, "_vocab_size_cap", vocab_size)
    setattr(tokenizer, "_n_positions_cap", n_positions)
    print(f"vocab_size={vocab_size}, n_positions={n_positions}")

    ds = PromptCompletionDataset(test_data_path)
    raw_items = ds.items
    loader = DataLoader(ds, batch_size=16, collate_fn=lambda x: collate_fn_clm(x, tokenizer))

    # ADDED: create output dir next to checkpoint dir if possible, else CWD
    out_dir = os.path.dirname(ckpt_dir) if os.path.isdir(ckpt_dir) else os.getcwd()
    os.makedirs(out_dir, exist_ok=True)

    # ADDED: init W&B offline (one run), will be saved under WANDB_DIR and can be synced later
    run = wandb.init(
        project=os.getenv("WANDB_PROJECT", "counting"),
        name="eval-gpt2-binned",
        mode=os.getenv("WANDB_MODE", "offline"),
        dir=os.getenv("WANDB_DIR", os.path.join(os.getcwd(), "wandb")),
        config={
            "checkpoint": ckpt_dir,
            "bin_width": bin_width,
            "vocab_size": vocab_size,
            "n_positions": n_positions,
        },
        reinit=True
    )  # ADDED

    evaluate_model(model, tokenizer, loader, raw_items, device, out_dir, bin_width=bin_width, wandb_run=run)

    run.finish()  # ADDED

if __name__ == "__main__":
    main()

