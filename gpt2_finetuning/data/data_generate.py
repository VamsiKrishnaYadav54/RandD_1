# data/data_generate.py
import os
import json
import csv
import random
import argparse
from typing import List, Tuple

def make_bits(L: int, k: int) -> List[int]:
    arr = [1]*k + [0]*(L-k)
    random.shuffle(arr)
    return arr

def render(bits: List[int]) -> str:
    return " ".join(map(str, bits))

def gen_dataset(n_sequences: int, min_len: int, max_len: int, seed: int) -> Tuple[List[dict], List[dict]]:
    """
    Generate:
      - pc: prompt+completion pairs (2 per unique sequence, for d=0 and d=1)
      - meta: one row per unique sequence with counts
    """
    random.seed(seed)
    seen = set()
    pc, meta = [], []
    attempts, max_attempts = 0, n_sequences * 50
    while len(meta) < n_sequences and attempts < max_attempts:
        attempts += 1
        L = random.randint(min_len, max_len)
        k = random.randint(0, L)
        bits = make_bits(L, k)
        seq_txt = render(bits)
        if seq_txt in seen:
            continue
        seen.add(seq_txt)

        c1 = k
        c0 = L - k

        # Two pairs per sequence: one for d=0, one for d=1
        for d, cnt in [(0, c0), (1, c1)]:
            prompt = f"sequence: {seq_txt} | query: count {d}s | answer:"
            completion = f" {cnt}"  # leading space; EOS will be handled by the tokenizer/generator
            pc.append({"sequence": seq_txt, "d": d, "prompt": prompt, "completion": completion})

        meta.append({"sequence": seq_txt, "length": L, "count_0": c0, "count_1": c1})

    return pc, meta

def split_by_sequence(meta: List[dict], train: float, val: float, test: float, seed: int):
    # Check ratios
    total = train + val + test
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Splits must sum to 1.0, got {total}")

    seqs = [m["sequence"] for m in meta]
    rnd = random.Random(seed)
    rnd.shuffle(seqs)

    n = len(seqs)
    n_train = int(round(train * n))
    n_val = int(round(val * n))
    n_test = n - n_train - n_val

    train_seqs = set(seqs[:n_train])
    val_seqs   = set(seqs[n_train:n_train + n_val])
    test_seqs  = set(seqs[n_train + n_val:])

    split_map = {}
    for s in train_seqs: split_map[s] = "train"
    for s in val_seqs:   split_map[s] = "val"
    for s in test_seqs:  split_map[s] = "test"
    return split_map

def write_jsonl(path: str, rows: List[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")

def write_meta_csv(path: str, meta_rows: List[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ["sequence", "length", "count_0", "count_1", "split"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in meta_rows:
            w.writerow(m)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2**18, help="number of unique sequences to generate")
    ap.add_argument("--min_len", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=float, default=0.98)
    ap.add_argument("--val", type=float, default=0.01)
    ap.add_argument("--test", type=float, default=0.01)
    ap.add_argument("--out_dir", type=str, default="data")
    args = ap.parse_args()

    pc, meta = gen_dataset(args.n, args.min_len, args.max_len, args.seed)
    print(f"Generated sequences: {len(meta)} | pairs: {len(pc)}")

    split_map = split_by_sequence(meta, args.train, args.val, args.test, seed=args.seed)

    # Attach split to meta
    meta_with_split = []
    for m in meta:
        sp = split_map[m["sequence"]]
        mm = dict(m); mm["split"] = sp
        meta_with_split.append(mm)

    # Route pairs to their split (keep both d=0 and d=1 together)
    train_rows, val_rows, test_rows = [], [], []
    for r in pc:
        sp = split_map[r["sequence"]]
        if sp == "train": train_rows.append(r)
        elif sp == "val": val_rows.append(r)
        else: test_rows.append(r)

    # Write outputs
    write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train_rows)
    write_jsonl(os.path.join(args.out_dir, "val.jsonl"),   val_rows)
    write_jsonl(os.path.join(args.out_dir, "test.jsonl"),  test_rows)
    write_meta_csv(os.path.join(args.out_dir, "meta_with_split.csv"), meta_with_split)

    print(f"Wrote: {len(train_rows)} train pairs, {len(val_rows)} val pairs, {len(test_rows)} test pairs")
    print(f"Files:")
    print(f"- {os.path.join(args.out_dir, 'train.jsonl')}")
    print(f"- {os.path.join(args.out_dir, 'val.jsonl')}")
    print(f"- {os.path.join(args.out_dir, 'test.jsonl')}")
    print(f"- {os.path.join(args.out_dir, 'meta_with_split.csv')}")

if __name__ == "__main__":
    main()
