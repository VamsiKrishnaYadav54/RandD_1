# training/test_infer.py
import os, sys, torch, csv
from transformers import AutoModelForCausalLM, GPT2TokenizerFast
from tabulate import tabulate  # nice table formatting (pip install tabulate)

def main():
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs/runs/gpt2-1L/checkpoint-69000"
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    print("Loading from:", ckpt_dir)

    tokenizer = GPT2TokenizerFast.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, local_files_only=True).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    def build_inputs(prompt: str):
        enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt", return_attention_mask=True)
        input_ids = enc.input_ids[0].tolist()
        attn = enc.attention_mask[0].tolist()
        if tokenizer.bos_token_id is not None:
            input_ids = [tokenizer.bos_token_id] + input_ids
            attn = [1] + attn
        return (
            torch.tensor([input_ids], dtype=torch.long).to(device),
            torch.tensor([attn], dtype=torch.long).to(device),
            len(input_ids),
        )

    def generate_count(seq: str, d: int, max_new_tokens: int = 5):
        prompt = f"sequence: {seq} | query: count {d}s | answer:"
        input_ids, attention_mask, L = build_inputs(prompt)
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,
        )
        gen_ids = out[0][L:]  # only new tokens
        text_full = tokenizer.decode(out[0], skip_special_tokens=False)
        text_ans = tokenizer.decode(gen_ids, skip_special_tokens=False)
        return text_full, text_ans.strip()

    # ====== Define test cases ======
    tests = [
    # === Easy (mostly correct) ===
    ("0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0", 0, "18"),  # all zeros
    ("0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0", 1, "0"),
    ("0 0 0 1 1 1 1 1", 0, "3"),
    ("0 0 0 1 1 1 1 1", 1, "5"),
    ("0 0 0 1 1", 1, "2"),
    ("1 0 1 1 1 0 0 1", 0, "3"),
    ("1 0 1 1 0 0 1", 1, "4"),

    # === Moderate complexity ===
    ("1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1", 0, "0"), 
    ("1 1 1 1 1 1 1", 0, "0"),
    ("1 1 1 1 1 1 1", 1, "7"),
    ("0 0 0 0 0 0 0", 1, "0"),
    ("0 0 0 0 0 0 0", 0, "7"),      
    ("0 1 0 1 0 1 0 1", 0, "4"),                       # alternating
    ("1 0 0 1 1 0 1 0 0 1", 1, "5"),                   # mixed
    ("1 0 0 1 1 0 1 0 0 1", 0, "5"),                   # same seq, count 0s
    ("0 1 1 0 1 1 0 1 0", 0, "4"),                     # confusing alternation

    # === Harder (long, mixed) ===
    ("1 1 0 0 1 0 0 1 1 1 0 1 0 1 1 0 1 1 0 0 0 0 0 0 1 1 0 1 0 0 0 1", 0, "17"),
    ("1 1 0 0 1 0 0 1 1 1 0 1 0 1 1 0 1 1 1 1 1 0 0 1 0 1 1 1 0 1 0", 1, "19"),
    ("0 0 1 0 0 1 1 1 0 0 0 1 1 0 1 0 1 0 0 1", 0, "11"),
    ("0 0 1 0 0 1 1 1 0 0 0 1 1 0 1 0 1 0 0 1", 1, "9"),

    # === Edge cases ===
    ("", 0, "0"),                     # empty input
    ("0", 1, "0"),                    # single token (wrong digit)
    ("1", 1, "1"),                    # single token (correct digit)
    ("0 1 0 1 0 1 0 1 0 1 0 1 0 1", 0, "7"), # alternating pattern, longer
    ("1 1 1 1 1 1 1 0 0 0 0 0 1 1 0 0 1 1", 0, "7"),   # mixed cluster
]


    results = []
    print("\nRunning inference...\n")

    for seq, d, expected in tests:
        full_text, answer = generate_count(seq, d)
        is_correct = expected in answer  # simple string check
        results.append({
            "sequence": seq,
            "digit": d,
            "expected": expected,
            "predicted": answer,
            "correct": "✅" if is_correct else "❌"
        })
        print(f"Input: {seq} | count {d}s | Pred: '{answer}' | Exp: '{expected}' -> {results[-1]['correct']}")

    # ====== Pretty summary table ======
    print("\n" + "=" * 60)
    print("📊 Prediction Summary")
    print("=" * 60)
    table = [(r["sequence"], r["digit"], r["expected"], r["predicted"], r["correct"]) for r in results]
    print(tabulate(table, headers=["Sequence", "Digit", "Expected", "Predicted", "Correct"], tablefmt="grid"))

    # # ====== Save CSV for later analysis ======
    # out_csv = "test_predictions.csv"
    # with open(out_csv, "w", newline="") as f:
    #     writer = csv.DictWriter(f, fieldnames=["sequence", "digit", "expected", "predicted", "correct"])
    #     writer.writeheader()
    #     writer.writerows(results)
    # print(f"\nSaved results to: {out_csv}")

if __name__ == "__main__":
    main()
