import os, json, torch, wandb
from dataclasses import dataclass
from typing import List, Dict, Optional
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    Trainer, TrainingArguments, PreTrainedTokenizerBase, GPT2Config, EarlyStoppingCallback, TrainerCallback
)

# ----------------- GPU memory helpers (rank-0 only logging) -----------------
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
# ---------------------------------------------------------------------------

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
TRAIN_JSONL = os.path.join(PROJECT_ROOT, "data", "train.jsonl")
VAL_JSONL   = os.path.join(PROJECT_ROOT, "data", "val.jsonl")
OUTPUT_DIR  = os.path.join(PROJECT_ROOT, "outputs", "runs", "gpt2-2L")
LOCAL_TOK_DIR = os.path.join(PROJECT_ROOT, "models", "gpt2_offline")

# Choose a checkpoint to resume from (CHANGE THIS if resuming from a different step)
RESUME_CKPT = os.path.join(OUTPUT_DIR, "checkpoint-34000")  # <-- CHANGED: set your resume checkpoint dir here

def load_pc(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append({"prompt": obj["prompt"], "completion": obj["completion"]})
    if is_rank0():
        print("Loaded examples:", len(items))
    return items

# Pure CLM dataset: labels == input_ids (Trainer will do shift); include BOS and EOS in inputs
class CountingCLMDataset(Dataset):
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
        # Tokenize without auto specials; we add explicit BOS/EOS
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

        # Pure CLM: labels = input_ids (Trainer shifts internally)
        labels = input_ids.copy()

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
            max_len = ((max_len + m - 1) // m) * m

        def pad_1d(x, val, L):
            return x + [val] * (L - len(x))

        input_ids, attention_mask, labels = [], [], []
        for f in features:
            ids = f["input_ids"].tolist()
            att = f["attention_mask"].tolist()
            lab = f["labels"].tolist()

            ids = pad_1d(ids, pad_id, max_len)
            att = pad_1d(att, 0, max_len)
            lab = pad_1d(lab, -100, max_len)  # -100 padding so loss ignores pads

            input_ids.append(torch.tensor(ids, dtype=torch.long))
            attention_mask.append(torch.tensor(att, dtype=torch.long))
            labels.append(torch.tensor(lab, dtype=torch.long))

        return {
            "input_ids": torch.stack(input_ids, 0),
            "attention_mask": torch.stack(attention_mask, 0),
            "labels": torch.stack(labels, 0),
        }

def main():
    os.makedirs(os.path.dirname(OUTPUT_DIR), exist_ok=True)

    # W&B OFFLINE defaults for air-gapped compute nodes
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_PROJECT", "counting")  # <-- CHANGED: keep consistent with your SLURM env
    os.environ.setdefault("WANDB_DIR", os.path.join(OUTPUT_DIR, "wandb"))
    # Resume same W&B run if rerunning (helps keep one run to sync)
    os.environ.setdefault("WANDB_RESUME", "allow")      # <-- ADDED
    os.environ.setdefault("WANDB_RUN_ID", "2L-transformer")  # <-- ADDED: stable ID; matches run_name below

    # Tokenizer (offline local)
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_TOK_DIR, local_files_only=True)
    # Ensure distinct BOS/EOS/PAD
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

    # Model config (2-layer GPT-2)
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_layer=2,
        n_head=16,
        n_embd=768,
        n_positions=512,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        # Optional regularization if needed:
        # attn_pdrop=0.1, resid_pdrop=0.1, embd_pdrop=0.1,
    )
    model = AutoModelForCausalLM.from_config(config)
    if added:
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id

    # Data
    train_items = load_pc(TRAIN_JSONL)
    val_items   = load_pc(VAL_JSONL)
    train_dataset = CountingCLMDataset(train_items, tokenizer, max_length=512)
    eval_dataset  = CountingCLMDataset(val_items, tokenizer, max_length=512)

    collator = CompletionOnlyCollator(tokenizer, pad_to_multiple_of=8)

    # Quick id range probe (rank-0 only)
    if is_rank0():
        from torch.utils.data import DataLoader
        batch = next(iter(DataLoader(train_dataset, batch_size=4, collate_fn=collator)))
        vocab_size = model.get_input_embeddings().num_embeddings
        print("vocab_size:", vocab_size, "min/max ids:", int(batch["input_ids"].min()), int(batch["input_ids"].max()))
        assert int(batch["input_ids"].max()) < vocab_size

    # Training args
    # Effective global batch = per_device_bs * num_gpus * grad_accum
    per_device_bs = 64
    grad_accum = 1  # increase to grow global batch without more VRAM

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs,
        learning_rate=3.2e-4,   # global 256 at 4 GPUs * 64 * 1; scale linearly if you change
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=500,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        bf16=True,  # A100-friendly

        # Logging/eval/save (NOTE: using eval_strategy for your installed HF version)
        eval_strategy="steps",        # <-- CHANGED: eval_strategy (compat)
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=3,
        logging_steps=50,
        run_name="2L-transformer",    # <-- CHANGED: matches WANDB_RUN_ID above
        report_to=["wandb"],

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    # W&B init (rank-0 only)
    if is_rank0():
        wandb.init(
            project=os.getenv("WANDB_PROJECT"),
            name=args.run_name,
            mode=os.getenv("WANDB_MODE", "offline"),
            dir=os.getenv("WANDB_DIR"),
            resume=os.getenv("WANDB_RESUME", "allow"),
            id=os.getenv("WANDB_RUN_ID", args.run_name),  # <-- ADDED: stable ID
            config={
                "n_layer": config.n_layer, "n_head": config.n_head, "n_embd": config.n_embd,
                "per_device_bs": per_device_bs, "grad_accum": grad_accum,
                "lr": args.learning_rate, "warmup_ratio": args.warmup_ratio,
                "scheduler": str(args.lr_scheduler_type), "weight_decay": args.weight_decay, "bf16": True
            },
        )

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

    # Resume from checkpoint if path exists
    if RESUME_CKPT and os.path.isdir(RESUME_CKPT):
        trainer.train(resume_from_checkpoint=RESUME_CKPT)  # <-- ADDED: resume
    else:
        trainer.train()

    if is_rank0():
        wandb.finish()

    # Optional: clean DDP teardown warning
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

