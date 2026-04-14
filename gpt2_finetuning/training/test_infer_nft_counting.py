# training/test_infer_ft_counting.py
import os, sys, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    # Default to base GPT-2 folder; override by passing a path on the CLI
    ckpt_dir = sys.argv[1] if len(sys.argv) > 1 else "models/gpt2"

    # Strict offline flags
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    print("Loading from:", ckpt_dir)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, local_files_only=True).eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # If the base GPT-2 has no pad token, prefer using the one saved in your local folder.
    # If still None, alias PAD to EOS just for generation-time padding.
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    def build_inputs(prompt: str):
        enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt", return_attention_mask=True)
        ids = enc.input_ids[0].tolist()
        att = enc.attention_mask[0].tolist()
        if tokenizer.bos_token_id is not None:
            ids = [tokenizer.bos_token_id] + ids
            att = [1] + att
        input_ids = torch.tensor([ids], dtype=torch.long).to(device)
        attention_mask = torch.tensor([att], dtype=torch.long).to(device)
        return input_ids, attention_mask, len(ids)

    def generate_count(seq: str, d: int, max_new_tokens: int = 6):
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
        text_full = tokenizer.decode(out[0], skip_special_tokens=False)
        gen_ids = out[0][L:]
        text_ans = tokenizer.decode(gen_ids, skip_special_tokens=False)
        m = re.search(r"(-?\d+)", text_ans)
        pred_num = m.group(1) if m else "N/A"
        print(text_full)
        print("Only answer ->", repr(text_ans), "| Parsed:", pred_num)

    tests = [
        ("1 1 1 1 1", 0),
        ("1 0 1 1 0 0 1", 1),
        ("0 0 0 1 1 1 1 1", 0),
        ("0 0 0 1 1", 1),
        ("1 0 1 1 1 0 0 1", 0),
        ("1 0 1 1 0 0 1", 1),
    ]
    for seq, d in tests:
        generate_count(seq, d)

if __name__ == "__main__":
    main()

