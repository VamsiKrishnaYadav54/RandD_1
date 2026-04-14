# test_llama32_3b_local.py
import os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

MODEL_DIR = os.path.expanduser("/home/cccp/25m2125/VAMSI/RandD_1/gpt2_finetuning/models/llama/Llama-3.2-3B-Instruct")

tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
model.eval().to("cuda")

prompt = "sequence: 0 1 1 0 1 0 0 1 | query: count 1s | answer:"
x = tok(prompt, return_tensors="pt").to("cuda")
with torch.no_grad():
    y = model.generate(**x, max_new_tokens=16, do_sample=False,
                       eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
print(tok.decode(y[0], skip_special_tokens=True))

