import os, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Point to your fine-tuned directory (parent or specific checkpoint-XXXX)
CKPT_DIR = "outputs/runs/checkpoints/gpt2_50k-2/checkpoint-2000"

# Strict offline (optional)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Load tokenizer + model from the same directory
print("Loading from:", CKPT_DIR)
tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(CKPT_DIR, local_files_only=True).eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# Ensure model has a pad id for generate()
if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
    model.config.pad_token_id = tokenizer.pad_token_id

def generate_count(seq: str, d: int, max_new_tokens: int = 2, trailing_space=True):
    # Prompt EXACTLY as training; optionally append a trailing space to encourage " 3" token
    prompt = f"sequence: {seq} | query: count {d}s | answer:"
    # if trailing_space:
    #    prompt = prompt + " "

    # Do NOT prepend BOS at inference to avoid BOS/EOS alias early-stop
    enc = tokenizer(prompt, add_special_tokens=True, return_tensors="pt", return_attention_mask=True)
    input_ids = enc.input_ids.to(device)
    attention_mask = enc.attention_mask.to(device)
    L = input_ids.size(1)

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        min_new_tokens=1,                      # force emitting at least one token
        eos_token_id=tokenizer.eos_token_id,   # allow clean stop if learned
        pad_token_id=tokenizer.pad_token_id,
        do_sample=False,
    )

    # Decode full and only the newly generated suffix
    text_full = tokenizer.decode(out[0], skip_special_tokens=False)
    gen_ids = out[0][L:]                      # strictly after the prompt prefix
    text_ans = tokenizer.decode(gen_ids, skip_special_tokens=False)

    # Extract the first integer
    m = re.search(r"(-?\d+)", text_ans)
    pred_num = m.group(1) if m else "N/A"

    print("PROMPT:", prompt)
    print("FULL:  ", text_full)
    print("ANS:   ", repr(text_ans), "| Parsed:", pred_num)
    print("-" * 60)

tests = [
    ("1 1 1 1 1", 0),               # expect 0
    ("1 0 1 1 0 0 1", 1),           # expect 4
    ("0 0 0 1 1 1 1 1", 0),         # expect 3
    ("0 0 0 1 1", 1),               # expect 2
    ("1 0 1 1 1 0 0 1", 0),         # expect 3
    ("1 0 1 1 0 0 1", 1),           # expect 4
]

for seq, d in tests:
    generate_count(seq, d, max_new_tokens=2, trailing_space=True)

