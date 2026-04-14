# import os, sys, json, re, torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# _num_pat = re.compile(r"(-?\d+)")

# def extract_number(text: str):
#     m = _num_pat.search(text)
#     return m.group(1) if m else None

# def load_jsonl(path):
#     items = []
#     with open(path, "r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             items.append(json.loads(line))
#     return items

# def main():
#     print(">>> find_one_correct_and_wrong starting")
#     ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/checkpoints/gpt2/checkpoint-117000"
#     test_path = sys.argv[2] if len(sys.argv) > 2 else "data/test.jsonl"
#     out_path = sys.argv[3] if len(sys.argv) > 3 else "analysis/one_correct_and_wrong.jsonl"
#     bin_width = int(sys.argv[4]) if len(sys.argv) > 4 else 20  # length bin for "similar length"

#     os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
#     os.environ.setdefault("HF_HUB_OFFLINE", "1")

#     print(f"Loading model/tokenizer from {ckpt_dir}")
#     tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
#     model = AutoModelForCausalLM.from_pretrained(ckpt_dir, local_files_only=True)
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model.to(device)
#     model.eval()

#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
#     if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
#         model.config.pad_token_id = tokenizer.pad_token_id

#     items = load_jsonl(test_path)
#     print(f"Loaded {len(items)} test examples")

#     # For each length bin, track first correct and first wrong
#     bins = {}  # bin_start -> {"correct": ex, "wrong": ex}
#     found_pair = None

#     with torch.no_grad():
#         for ex in items:
#             prompt = ex["prompt"]
#             gold_completion = ex["completion"]

#             # Tokenize prompt only, measure prompt length
#             enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
#             input_ids = enc["input_ids"].to(device)
#             attn_mask = enc["attention_mask"].to(device)
#             prompt_len = input_ids.shape[1]
#             b = (prompt_len // bin_width) * bin_width

#             # Build full input (optionally add BOS)
#             if tokenizer.bos_token_id is not None:
#                 bos = torch.tensor([[tokenizer.bos_token_id]], device=device)
#                 input_ids_full = torch.cat([bos, input_ids], dim=1)
#                 attn_full = torch.cat([torch.ones_like(bos), attn_mask], dim=1)
#                 prefix_len = input_ids_full.shape[1]
#             else:
#                 input_ids_full = input_ids
#                 attn_full = attn_mask
#                 prefix_len = prompt_len

#             # Generate a short numeric answer
#             gen = model.generate(
#                 input_ids=input_ids_full,
#                 attention_mask=attn_full,
#                 max_new_tokens=6,
#                 eos_token_id=tokenizer.eos_token_id,
#                 pad_token_id=tokenizer.pad_token_id,
#                 do_sample=False,
#             )
#             gen_suffix = gen[0, prefix_len:]
#             pred_text = tokenizer.decode(gen_suffix, skip_special_tokens=False)

#             gold_num = extract_number(gold_completion)
#             pred_num = extract_number(pred_text)
#             correct = (gold_num is not None and pred_num is not None and gold_num == pred_num)

#             if b not in bins:
#                 bins[b] = {"correct": None, "wrong": None}

#             slot = "correct" if correct else "wrong"
#             if bins[b][slot] is None:
#                 bins[b][slot] = {
#                     "prompt": prompt,
#                     "gold_completion": gold_completion,
#                     "pred_completion": pred_text,
#                     "prompt_len_tokens": int(prefix_len),
#                     "bin_start": b,
#                     "gold_num": gold_num,
#                     "pred_num": pred_num,
#                 }

#             # As soon as any bin has both, we can stop early
#             if bins[b]["correct"] is not None and bins[b]["wrong"] is not None:
#                 found_pair = bins[b]
#                 print(f"Found pair in bin [{b}, {b+bin_width-1}] at prompt_len={prefix_len}")
#                 break

#     if found_pair is None:
#         print("Did not find a bin with both correct and wrong examples.")
#         all_correct = next((v["correct"] for v in bins.values() if v["correct"] is not None), None)
#         all_wrong   = next((v["wrong"]   for v in bins.values() if v["wrong"]   is not None), None)
#         pair = []
#         if all_correct is not None:
#             pair.append(all_correct)
#         if all_wrong is not None:
#             pair.append(all_wrong)
#     else:
#         pair = [found_pair["correct"], found_pair["wrong"]]

#     # CHANGED: always try to write whatever we have
#     os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
#     with open(out_path, "w", encoding="utf-8") as f:
#         for ex in pair:
#             f.write(json.dumps(ex, ensure_ascii=False) + "\n")
#     print(f"Wrote {len(pair)} examples to {out_path}")

#     print("Contents:")
#     for ex in pair:
#         print("-----")
#         print("prompt_len_tokens:", ex["prompt_len_tokens"], "bin_start:", ex["bin_start"])
#         print("prompt:", ex["prompt"])
#         print("gold_completion:", repr(ex["gold_completion"]))
#         print("pred_completion:", repr(ex["pred_completion"]))
#         print("gold_num:", ex["gold_num"], "pred_num:", ex["pred_num"])


import os, sys, json, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

print(">>> script imported")

_num_pat = re.compile(r"(-?\d+)")

def extract_number(text: str):
    m = _num_pat.search(text)
    return m.group(1) if m else None

def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def main():
    print(">>> main() starting")
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/checkpoints/gpt2/checkpoint-117000"
    test_path = sys.argv[2] if len(sys.argv) > 2 else "data/test.jsonl"
    out_path = sys.argv[3] if len(sys.argv) > 3 else "analysis/gpt2_one_correct_wrong.jsonl"
    bin_width = int(sys.argv[4]) if len(sys.argv) > 4 else 10

    print("ckpt_dir:", ckpt_dir)
    print("test_path:", test_path)
    print("out_path:", out_path)

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    print("Loading tokenizer/model...")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    print("Model on device:", device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    items = load_jsonl(test_path)
    print(f"Loaded {len(items)} test examples")

    bins = {}
    found_pair = None

    with torch.no_grad():
        for idx, ex in enumerate(items):
            if idx % 1000 == 0:
                print("... processed", idx)
            prompt = ex["prompt"]
            gold_completion = ex["completion"]

            enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            prompt_len = input_ids.shape[1]
            b = (prompt_len // bin_width) * bin_width

            if tokenizer.bos_token_id is not None:
                bos = torch.tensor([[tokenizer.bos_token_id]], device=device)
                input_ids_full = torch.cat([bos, input_ids], dim=1)
                attn_full = torch.cat([torch.ones_like(bos), attn_mask], dim=1)
                prefix_len = input_ids_full.shape[1]
            else:
                input_ids_full = input_ids
                attn_full = attn_mask
                prefix_len = prompt_len

            gen = model.generate(
                input_ids=input_ids_full,
                attention_mask=attn_full,
                max_new_tokens=6,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=False,
            )
            gen_suffix = gen[0, prefix_len:]
            pred_text = tokenizer.decode(gen_suffix, skip_special_tokens=False)

            gold_num = extract_number(gold_completion)
            pred_num = extract_number(pred_text)
            correct = (gold_num is not None and pred_num is not None and gold_num == pred_num)

            if b not in bins:
                bins[b] = {"correct": None, "wrong": None}

            slot = "correct" if correct else "wrong"
            if bins[b][slot] is None:
                bins[b][slot] = {
                    "prompt": prompt,
                    "gold_completion": gold_completion,
                    "pred_completion": pred_text,
                    "prompt_len_tokens": int(prefix_len),
                    "bin_start": b,
                    "gold_num": gold_num,
                    "pred_num": pred_num,
                }

            if bins[b]["correct"] is not None and bins[b]["wrong"] is not None:
                found_pair = bins[b]
                print(f"Found pair in bin [{b}, {b+bin_width-1}], example idx={idx}")
                break

    pair = []
    if found_pair is not None:
        pair = [found_pair["correct"], found_pair["wrong"]]
    else:
        print("Did not find a bin with both correct and wrong examples.")
        for v in bins.values():
            if v["correct"] is not None:
                pair.append(v["correct"])
                break
        for v in bins.values():
            if v["wrong"] is not None:
                pair.append(v["wrong"])
                break

    print("Number of examples chosen:", len(pair))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in pair:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pair)} examples to {out_path}")

if __name__ == "__main__":
    main()
