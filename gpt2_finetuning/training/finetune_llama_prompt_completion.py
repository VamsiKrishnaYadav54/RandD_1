# training/finetune_llama_prompt_completion.py
import os, json, torch, wandb
# Enable TF32 math on Ampere/Hopper for speed (has minimal accuracy impact for CLM)
try:
    # Matmul precision on CUDA: "ieee" (strict), "high", or "medium"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    # cuDNN FP32 convolution precision: "fp32", "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"
except Exception:
    pass
from dataclasses import dataclass
from typing import List, Dict, Optional
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    Trainer, TrainingArguments, PreTrainedTokenizerBase,
    EarlyStoppingCallback, TrainerCallback
)

# ----------------- DDP rank helpers + GPU mem debug -----------------
def is_rank0():
    return int(os.environ.get("RANK", "0")) == 0

def print_gpu_mem(prefix=""):
    if not torch.cuda.is_available() or not is_rank0():
        return
    n = torch.cuda.device_count()
    for d in range(n):
        with torch.cuda.device(d):
            free, total = torch.cuda.mem_get_info()
            allocated = torch.cuda.memory_allocated(d)
            reserved = torch.cuda.memory_reserved(d)
            print(f"{prefix} dev{d}: free={free/1024**2:.0f} MiB total={total/1024**2:.0f} MiB "
                  f"alloc={allocated/1024**2:.0f} MiB reserved={reserved/1024**2:.0f} MiB", flush=True)

class GpuMemCallback(TrainerCallback):
    def __init__(self, every_steps: int = 1000):
        self.every_steps = every_steps
    def on_train_begin(self, args, state, control, **kwargs):
        print_gpu_mem(prefix="begin train")
    def on_step_end(self, args, state, control, **kwargs):
        if is_rank0() and state.global_step and state.global_step % self.every_steps == 0:
            print_gpu_mem(prefix=f"step {state.global_step}")
    def on_evaluate(self, args, state, control, **kwargs):
        print_gpu_mem(prefix=f"after eval step {state.global_step}")
    def on_train_end(self, args, state, control, **kwargs):
        print_gpu_mem(prefix="end train")
# --------------------------------------------------------------------

# ------------- NEW: rank/device helpers for proper torchrun binding ----------
def get_rank_info():
    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world = int(os.environ.get("WORLD_SIZE", "-1"))
    return rank, local_rank, world

def set_device_from_local_rank():
    if torch.cuda.is_available():
        _, local_rank, _ = get_rank_info()
        if local_rank >= 0:
            torch.cuda.set_device(local_rank)

def log_rank(stage):
    rank, local_rank, world = get_rank_info()
    dev = torch.cuda.current_device() if torch.cuda.is_available() else -1
    alloc = torch.cuda.memory_allocated(dev)/1024**2 if dev != -1 else 0.0
    print(f"[{stage}] RANK={rank} LOCAL_RANK={local_rank} WORLD={world} DEV={dev} "
          f"alloc={alloc:.0f} MiB", flush=True)
# ------------------------------------------------------------------------------

# Paths (align with your tree)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
MODEL_DIR   = os.path.join(PROJECT_ROOT, "models", "llama", "Llama-3.2-3B-Instruct")
TRAIN_JSONL = os.path.join(PROJECT_ROOT, "data", "train.jsonl")
VAL_JSONL   = os.path.join(PROJECT_ROOT, "data", "val.jsonl")
OUTPUT_DIR  = os.path.join(PROJECT_ROOT, "outputs", "runs", "checkpoints", "llama32-3b")

# Offline defaults
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# W&B offline defaults
os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_PROJECT", "counting")
os.environ.setdefault("WANDB_DIR", os.path.join(OUTPUT_DIR, "wandb"))

def load_pairs(path: str) -> List[Dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            items.append({"prompt": o["prompt"], "completion": o["completion"]})
    if is_rank0():
        print(f"Loaded examples from {os.path.basename(path)}:", len(items))
    return items

# Option A: Pure CLM labels = input_ids (Trainer applies causal shift).
class CountingCLMDataset(Dataset):
    def __init__(self, items: List[Dict], tokenizer: AutoTokenizer, max_length: int = 1024):
        self.items = items
        self.tok = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        ex = self.items[idx]
        prompt = ex["prompt"]
        completion = ex["completion"]
        prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        comp_ids   = self.tok(completion, add_special_tokens=False)["input_ids"]
        bos = self.tok.bos_token_id
        eos = self.tok.eos_token_id

        input_ids = []
        if bos is not None:
            input_ids.append(bos)
        input_ids.extend(prompt_ids)
        input_ids.extend(comp_ids)
        if eos is not None:
            input_ids.append(eos)

        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]

        attention_mask = [1] * len(input_ids)
        labels = input_ids.copy()

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

@dataclass
class PadCollator:
    tokenizer: PreTrainedTokenizerBase
    pad_to_multiple_of: Optional[int] = 8
    def __call__(self, features: List[Dict]):
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = ((max_len + m - 1)//m)*m
        def pad_1d(x, val, L): return x + [val]*(L - len(x))
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            ids = f["input_ids"].tolist()
            att = f["attention_mask"].tolist()
            lab = f["labels"].tolist()
            ids = pad_1d(ids, pad_id, max_len)
            att = pad_1d(att, 0, max_len)
            lab = pad_1d(lab, -100, max_len)
            input_ids.append(torch.tensor(ids, dtype=torch.long))
            attention_mask.append(torch.tensor(att, dtype=torch.long))
            labels.append(torch.tensor(lab, dtype=torch.long))
        return {
            "input_ids": torch.stack(input_ids, 0),
            "attention_mask": torch.stack(attention_mask, 0),
            "labels": torch.stack(labels, 0),
        }

def main():
    # NEW: bind this process to its GPU before any CUDA work
    set_device_from_local_rank()
    log_rank("begin")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load tokenizer/model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
    added = False
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"}); added = True

    if is_rank0():
        print("Tokenizer size:", len(tokenizer))
        print("BOS/EOS/PAD IDs:", tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    if added:
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # Data
    train_items = load_pairs(TRAIN_JSONL)
    val_items   = load_pairs(VAL_JSONL)
    train_dataset = CountingCLMDataset(train_items, tokenizer, max_length=1024)
    eval_dataset  = CountingCLMDataset(val_items,   tokenizer, max_length=1024)
    collator = PadCollator(tokenizer, pad_to_multiple_of=8)

    # Rank-0 quick probe (safe)
    if is_rank0():
        from torch.utils.data import DataLoader
        batch = next(iter(DataLoader(train_dataset, batch_size=4, collate_fn=collator)))
        vsz = model.get_input_embeddings().num_embeddings
        print("vocab_size:", vsz, "min/max ids:", int(batch["input_ids"].min()), int(batch["input_ids"].max()))
        assert int(batch["input_ids"].max()) < vsz

    # Micro-batch and accumulation
    per_device_bs = 8
    grad_accum = 4

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=1e-5,
        num_train_epochs=100,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,

        eval_strategy="steps",
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=3,
        logging_steps=50,

        report_to=["wandb"],
        run_name="llama32-3b-ft",

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        max_grad_norm=1.0,
        ddp_find_unused_parameters=False,
    )

    # Rank-0 W&B init
    if is_rank0():
        wandb.init(
            project=os.getenv("WANDB_PROJECT", "counting"),
            name=args.run_name,
            mode=os.getenv("WANDB_MODE", "offline"),
            dir=os.getenv("WANDB_DIR", os.path.join(OUTPUT_DIR, "wandb")),
            config={
                "per_device_bs": per_device_bs,
                "grad_accum": grad_accum,
                "lr": args.learning_rate,
                "warmup_ratio": args.warmup_ratio,
                "scheduler": str(args.lr_scheduler_type),
                "weight_decay": args.weight_decay,
                "bf16": True,
            },
        )

    # Optional per-rank step logger to prove multi-GPU activity
    class RankPrint(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if state.global_step % 1000 == 0:
                rank, local_rank, _ = get_rank_info()
                dev = torch.cuda.current_device() if torch.cuda.is_available() else -1
                alloc = torch.cuda.memory_allocated(dev)/1024**2 if dev != -1 else 0
                print(f"[step {state.global_step}] rank={rank} local_rank={local_rank} dev={dev} alloc={alloc:.0f} MiB", flush=True)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[
            GpuMemCallback(every_steps=1000),
            RankPrint(),  # NEW
            EarlyStoppingCallback(early_stopping_patience=25, early_stopping_threshold=1e-4),
        ],
    )

    print_gpu_mem(prefix="before trainer.train")
    trainer.train()

    if is_rank0():
        wandb.finish()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Graceful DDP teardown
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            if dist.get_rank() == 0:
                dist.barrier()
            dist.destroy_process_group()
    except Exception:
        pass

if __name__ == "__main__":
    main()

