import os, sys, json, re, math, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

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

    # ADDED: read model caps for safety (vocab size, positions) at first call via closures in main
    # These will be injected from main via tokenizer attributes to avoid signature changes.
    n_positions = getattr(tokenizer, "_n_positions_cap", 512)   # ADDED
    vocab_size  = getattr(tokenizer, "_vocab_size_cap", None)   # ADDED

    prompts, completions = [], []  # ADDED: carry raw strings for generation/metrics

    for ex in batch:
        prompt = ex["prompt"]
        completion = ex["completion"]
        prompts.append(prompt)       # ADDED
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

        # ADDED: truncate to model positional limit to avoid SDPA/causal mask OOB
        if len(ids) > n_positions:
            ids = ids[:n_positions]

        # ADDED: guard token id range if vocab_size is known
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

    # ADDED: return prompts/completions so evaluate_model can generate from prompt and score against completion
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

def evaluate_model(model, tokenizer, dataloader, raw_items, device):
    model.eval()
    total_examples = 0
    exact_matches = 0
    total_loss = 0.0
    total_tokens = 0
    item_offset = 0

    # ADDED: read caps for safe generation
    n_positions = getattr(tokenizer, "_n_positions_cap", 512)  # ADDED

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

                # Actual non-padded length that was fed for loss
                input_len = int((attention_mask[row] == 1).sum().item())

                # ADDED: bound prompt_prefix_len by what is in the row and by positional cap
                prompt_prefix_len = min(prompt_prefix_len, input_len, n_positions)  # ADDED

                # ADDED: headroom to keep total length <= n_positions; skip if none
                headroom = max(0, n_positions - prompt_prefix_len)  # ADDED
                if headroom <= 0:
                    total_examples += 1
                    continue

                # Generate strictly from the prompt prefix only
                gen = model.generate(
                    input_ids=input_ids[row:row+1, :prompt_prefix_len],   # start right after prompt
                    attention_mask=attention_mask[row:row+1, :prompt_prefix_len],
                    max_new_tokens=min(6, headroom),    # ADDED: cap so prompt+new <= n_positions
                    # min_new_tokens removed to avoid 0/invalid settings when headroom small
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    do_sample=False,
                )

                # Extract only the newly generated tokens
                gen_suffix = gen[0][prompt_prefix_len:]
                pred_text = tokenizer.decode(gen_suffix, skip_special_tokens=False)
                pred_num = extract_number(pred_text)

                # ADDED: use dataset completion directly for gold number (pure CLM labels include prompt)
                # Fall back to raw_items if batch completions not present
                true_comp = completions[row] if completions is not None else item.get("completion", "")
                true_num = extract_number(true_comp)  # ADDED

                if pred_num is not None and true_num is not None and pred_num == true_num:
                    exact_matches += 1
                total_examples += 1

            item_offset += B

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
    perplexity = math.exp(avg_loss) if math.isfinite(avg_loss) and avg_loss < 20 else float("inf")
    accuracy = exact_matches / total_examples if total_examples > 0 else 0.0

    print(f"Test samples: {total_examples}")
    print(f"Exact-prefix numeric accuracy: {exact_matches} / {total_examples} = {accuracy*100:.2f}%")
    print(f"Completion-token perplexity: {perplexity:.3f}")

def main():
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/gpt2-2L/checkpoint-34000"
    test_data_path = sys.argv[2] if len(sys.argv) > 2 else "data/test.jsonl"

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    print(f"Loading model/tokenizer from {ckpt_dir}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Ensure pad set for generation
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # ADDED: compute and store caps on tokenizer so collate can access without signature changes
    vocab_size = model.get_input_embeddings().num_embeddings  # ADDED
    n_positions = getattr(model.config, "n_positions", 512)   # ADDED
    setattr(tokenizer, "_vocab_size_cap", vocab_size)         # ADDED
    setattr(tokenizer, "_n_positions_cap", n_positions)       # ADDED
    print(f"vocab_size={vocab_size}, n_positions={n_positions}")  # ADDED

    ds = PromptCompletionDataset(test_data_path)
    raw_items = ds.items
    # ADDED: keep same callable name but via lambda to pass tokenizer with embedded caps
    loader = DataLoader(ds, batch_size=16, collate_fn=lambda x: collate_fn_clm(x, tokenizer))  # ADDED caps via tokenizer attrs

    evaluate_model(model, tokenizer, loader, raw_items, device)

if __name__ == "__main__":
    main()




