# training/new-eval-llama32-3b.py
import os, sys, json, re, math, csv, torch
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
import wandb

class PromptCompletionDataset(Dataset):
    def __init__(self, path):
        self.items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.items.append(json.loads(line))
    def __len__(self): return len(self.items)
    def __getitem__(self, idx): return self.items[idx]

def collate_fn_clm(batch, tokenizer):
    input_ids_list, attn_list, labels_list = [], [], []
    max_len = 0

    n_positions = getattr(tokenizer, "_n_positions_cap", None)   # no global cap
    vocab_size  = getattr(tokenizer, "_vocab_size_cap", None)

    prompts, completions = [], []
    prompt_lens, full_lens = [], []

    for ex in batch:
        prompt = ex["prompt"]; completion = ex["completion"]
        prompts.append(prompt); completions.append(completion)

        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        bos = tokenizer.bos_token_id
        eos = tokenizer.eos_token_id

        prefix = ([] if bos is None else [bos]) + p_ids
        prompt_len = len(prefix)

        ids = prefix + c_ids + ([] if eos is None else [eos])

        if n_positions is not None and len(ids) > n_positions:
            ids = ids[:n_positions]
            if prompt_len > len(ids):
                prompt_len = len(ids)

        if vocab_size is not None and ids:
            mx = max(ids); mn = min(ids)
            assert mn >= 0 and mx < vocab_size, f"token id out of range: min {mn}, max {mx}, vocab {vocab_size}"

        att = [1] * len(ids)
        labels = ids.copy()  # CLM (not used when loss is disabled)

        max_len = max(max_len, len(ids))
        input_ids_list.append(ids); attn_list.append(att); labels_list.append(labels)
        prompt_lens.append(prompt_len)
        full_lens.append(len(ids))

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    def pad_to_len(x, val): return x + [val]*(max_len - len(x))

    # Keep RIGHT padding (unchanged)
    input_ids = torch.tensor([pad_to_len(x, pad_id) for x in input_ids_list], dtype=torch.long)
    attention_mask = torch.tensor([pad_to_len(x, 0) for x in attn_list], dtype=torch.long)
    labels = torch.tensor([pad_to_len(x, -100) for x in labels_list], dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompts": prompts,
        "completions": completions,
        "prompt_lens": torch.tensor(prompt_lens, dtype=torch.int32),
        "full_lens": torch.tensor(full_lens, dtype=torch.int32),
    }

_num_pat = re.compile(r"(-?\d+)")

def extract_number(text: str):
    m = _num_pat.search(text)
    return m.group(1) if m else None

def evaluate_model(model, tokenizer, dataloader, raw_items, device, out_dir, bin_width=10, wandb_run=None):
    model.eval()
    total_examples = 0
    exact_matches = 0
    # total_loss = 0.0                        # COMMENTED: perplexity disabled
    # total_tokens = 0                        # COMMENTED: perplexity disabled

    per_example = []
    max_prompt_len_seen = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            prompts = batch["prompts"]
            completions = batch["completions"]
            prompt_lens = batch["prompt_lens"].tolist()
            full_lens = batch["full_lens"].tolist()

            # COMMENTED: skip full forward+loss to avoid time/memory
            # out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            # loss = out.loss
            # mask = (labels != -100)
            # n_lbl = mask.sum().item()
            # total_loss += loss.item() * max(n_lbl, 1)
            # total_tokens += n_lbl

            B = input_ids.size(0)
            max_prompt_len_seen = max(max_prompt_len_seen, max(prompt_lens))

            for i in range(B):
                pl = prompt_lens[i]
                fl = full_lens[i]
                fed_len = int((attention_mask[i] == 1).sum().item())
                pl = min(pl, fed_len)  # guard

                headroom = max(0, fed_len - pl) + 6
                if headroom <= 0 or pl <= 0:
                    total_examples += 1
                    per_example.append({"prompt_len": pl, "input_len": fl, "correct": 0})
                    continue

                gen = model.generate(
                    input_ids=input_ids[i:i+1, :pl],
                    attention_mask=attention_mask[i:i+1, :pl],
                    max_new_tokens=min(6, headroom),
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    do_sample=False,   # deterministic
                    temperature=None,  # prevent warnings
                    top_p=None,
                    top_k=None,
                )

                gen_suffix = gen[0][pl:]
                pred_text = tokenizer.decode(gen_suffix, skip_special_tokens=False)
                pred_num = extract_number(pred_text)
                true_num = extract_number(completions[i])

                correct = int(pred_num is not None and true_num is not None and pred_num == true_num)
                if correct:
                    exact_matches += 1
                total_examples += 1

                per_example.append({"prompt_len": pl, "input_len": fl, "correct": correct})

    # COMMENTED: perplexity disabled
    # avg_loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
    # perplexity = math.exp(avg_loss) if math.isfinite(avg_loss) and avg_loss < 20 else float("inf")
    perplexity = float("nan")  # keep field for logging; value NaN

    accuracy = exact_matches / total_examples if total_examples > 0 else 0.0

    print(f"Test samples: {total_examples}")
    print(f"Exact-prefix numeric accuracy: {exact_matches} / {total_examples} = {accuracy*100:.2f}%")
    print(f"Completion-token perplexity: {perplexity}")
    print(f"Max prompt_len seen: {max_prompt_len_seen}")

    detailed_csv = os.path.join(out_dir, "eval_detailed-llama32-3b.csv")
    with open(detailed_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt_len", "input_len", "correct"])
        writer.writeheader()
        writer.writerows(per_example)
    print(f"Wrote per-example CSV: {detailed_csv}")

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
    summary_csv = os.path.join(out_dir, f"eval_bins_w{bin_width}-llama32-3b.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["bin_start", "bin_end", "n", "correct", "accuracy"])
        writer.writeheader()
        writer.writerows(bin_rows)
    print(f"Wrote bin summary CSV: {summary_csv}")

    if wandb_run is not None:
        wandb_run.log({
            "test_accuracy": accuracy,
            "test_perplexity": perplexity,  # NaN
            "test_examples": total_examples,
            "bin_width": bin_width,
            "max_prompt_len": max_prompt_len_seen,
        })
        if bin_rows:
            cols = list(bin_rows[0].keys())
            data = [[row[c] for c in cols] for row in bin_rows]
            wandb_run.log({"bins_table": wandb.Table(columns=cols, data=data)})

def main():
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/checkpoints/llama32-3b/checkpoint-64000"
    test_data_path = sys.argv[2] if len(sys.argv) > 2 else "data/test.jsonl"
    bin_width = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_PROJECT", "counting")
    os.environ.setdefault("WANDB_DIR", os.path.join(os.getcwd(), "wandb"))

    print(f"Loading model/tokenizer from {ckpt_dir}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, local_files_only=True, torch_dtype=torch.bfloat16)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    vocab_size = model.get_input_embeddings().num_embeddings
    setattr(tokenizer, "_vocab_size_cap", vocab_size)
    setattr(tokenizer, "_n_positions_cap", None)  # no truncation
    print(f"vocab_size={vocab_size} (no global position cap)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    ds = PromptCompletionDataset(test_data_path)
    raw_items = ds.items
    loader = DataLoader(ds, batch_size=128, collate_fn=lambda x: collate_fn_clm(x, tokenizer))

    out_dir = os.path.dirname(ckpt_dir) if os.path.isdir(ckpt_dir) else os.getcwd()
    os.makedirs(out_dir, exist_ok=True)

    run = wandb.init(
        project=os.getenv("WANDB_PROJECT", "counting"),
        name="eval-llama32-3b-binned",
        mode=os.getenv("WANDB_MODE", "offline"),
        dir=os.getenv("WANDB_DIR", os.path.join(os.getcwd(), "wandb")),
        config={"checkpoint": ckpt_dir, "bin_width": bin_width, "no_global_cap": True},
        reinit=True
    )

    evaluate_model(model, tokenizer, loader, raw_items, device, out_dir, bin_width=bin_width, wandb_run=run)
    run.finish()

if __name__ == "__main__":
    main()

