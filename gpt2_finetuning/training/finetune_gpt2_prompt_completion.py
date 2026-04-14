# training/finetune_gpt2_prompt_completion.py
import os, json, torch, wandb  # CHANGED: added wandb
from dataclasses import dataclass
from typing import List, Dict, Optional
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    Trainer, TrainingArguments, PreTrainedTokenizerBase,
    EarlyStoppingCallback, TrainerCallback               # CHANGED: add callbacks
)

# ----------------- DDP rank helpers + GPU mem debug (NEW) -----------------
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
# --------------------------------------------------------------------------

# Paths (UNCHANGED except output dir default)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
MODEL_DIR   = os.path.join(PROJECT_ROOT, "models", "gpt2")                  # base GPT-2
TRAIN_JSONL = os.path.join(PROJECT_ROOT, "data", "train.jsonl")
VAL_JSONL   = os.path.join(PROJECT_ROOT, "data", "val.jsonl")
OUTPUT_DIR  = os.path.join(PROJECT_ROOT, "outputs", "runs", "checkpoints", "gpt2")

# Strict offline (UNCHANGED)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# W&B: safe defaults for offline/sync-later (NEW)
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

class PromptCompletionCLM(Dataset):

    def __init__(self, items: List[Dict], tokenizer: AutoTokenizer, max_length: int = 512):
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

        # Build inputs (CHANGED: keep EOS in both input & labels for clean stop)
        input_ids = []
        if bos is not None:
            input_ids.append(bos)
        input_ids.extend(prompt_ids)
        input_ids.extend(comp_ids)
        if eos is not None:
            input_ids.append(eos)

        attention_mask = [1] * len(input_ids)

        # Pure CLM: labels = input_ids (Trainer shifts internally)
        labels = input_ids.copy()

        # Truncate if needed (UNCHANGED)
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            attention_mask = attention_mask[:self.max_length]
            labels = labels[:self.max_length]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

@dataclass
class CompletionOnlyCollator:
    tokenizer: PreTrainedTokenizerBase
    pad_to_multiple_of: Optional[int] = 8
    def __call__(self, features: List[Dict]):
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = ((max_len + m - 1)//m)*m
        def pad_1d(x, val, L):
            return x + [val]*(L - len(x))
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
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Tokenizer/model (UNCHANGED but with rank-0 prints)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    added = False
    if tokenizer.bos_token is None:
        tokenizer.add_special_tokens({"bos_token": "<sos>"}); added = True
    if tokenizer.eos_token is None:
        tokenizer.add_special_tokens({"eos_token": "<eos>"}); added = True
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"}); added = True
    if is_rank0():
        print("Tokenizer size:", len(tokenizer))
        print("BOS/EOS/PAD IDs:", tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True)
    if added:
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id

    # Data (UNCHANGED)
    train_items = load_pairs(TRAIN_JSONL)
    val_items   = load_pairs(VAL_JSONL)
    train_dataset = PromptCompletionCLM(train_items, tokenizer, max_length=512)
    eval_dataset  = PromptCompletionCLM(val_items,   tokenizer, max_length=512)
    collator = CompletionOnlyCollator(tokenizer, pad_to_multiple_of=8)

    # Safety probe (rank-0 only) (UNCHANGED)
    if is_rank0():
        from torch.utils.data import DataLoader
        b = next(iter(DataLoader(train_dataset, batch_size=8, collate_fn=collator)))
        vsz = model.get_input_embeddings().num_embeddings
        print("vocab_size:", vsz, "min/max ids:", int(b["input_ids"].min()), int(b["input_ids"].max()))
        assert int(b["input_ids"].max()) < vsz

    # Effective global batch = per_device * num_gpus * grad_accum (CHANGED)
    per_device_bs = 64       # per GPU
    grad_accum = 1           # increase if you want larger global batch without OOM

    # TrainingArguments (CHANGED: multi-GPU friendly, W&B enabled, best-model at end)
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs,
        learning_rate=3.2e-4,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=500,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        save_steps=1000,
        save_total_limit=3,
        eval_strategy="steps",
        eval_steps=1000,
        eval_delay=0,
        logging_steps=50,

        # Logging to W&B (CHANGED)
        report_to=["wandb"],
        run_name="gpt2-ft",

        # Best model (CHANGED)
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Mixed precision (optional): enable if your GPUs support bf16/fp16
        bf16=True,
        # fp16=True,
    )

    # Rank-0 W&B init (NEW)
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
            },
        )

    # Trainer (CHANGED: add EarlyStopping + GPU mem callback)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[
            GpuMemCallback(every_steps=1000),
            EarlyStoppingCallback(early_stopping_patience=25, early_stopping_threshold=1e-5),
        ],
    )

    print_gpu_mem(prefix="before trainer.train")
    trainer.train()

    # Rank-0 W&B finish (NEW)
    if is_rank0():
        wandb.finish()

    # Save final model + tokenizer (UNCHANGED; note load_best_model_at_end=True already restored best)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Graceful DDP teardown (NEW)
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

