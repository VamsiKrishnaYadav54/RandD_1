import json
import re
import matplotlib.pyplot as plt

# Path to the prompt/completion JSONL
jsonl_name = "/home/cccp/25m2125/VAMSI/RandD_1/two_layer_transformer/data/train.jsonl"

# Regex to capture the sequence text between "sequence:" and the next separator " | "
# Assumes prompts like: "<sos> sequence: 0 1 0 ... | query: count 0s | answer:"
seq_pattern = re.compile(r"sequence:\s*(.*?)\s*\|\s*query:", re.IGNORECASE)

total_zeros = 0
total_ones = 0
n_examples = 0

with open(jsonl_name, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        prompt = rec.get("prompt", "")
        # Extract the raw sequence substring
        m = seq_pattern.search(prompt)
        if not m:
            # If the prompt format deviates, skip or handle accordingly
            continue
        seq_txt = m.group(1)  # e.g., "0 1 1 0 0 1 ..."
        # Normalize by removing spaces
        seq_compact = seq_txt.replace(" ", "")
        # Count digits
        total_zeros += seq_compact.count("0")
        total_ones  += seq_compact.count("1")
        n_examples += 1


print(f"Parsed {n_examples} examples")
print(f"Total 0s: {total_zeros}")
print(f"Total 1s: {total_ones}")

# Plotting
labels = ["0", "1"]
counts = [total_zeros, total_ones]

plt.figure(figsize=(6, 4))
plt.bar(labels, counts, color=["red", "blue"])
plt.xlabel("Digit")
plt.ylabel("Total Count")
plt.title("Total Frequency of 0s and 1s in Dataset")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("/home/cccp/25m2125/VAMSI/RandD_1/two_layer_transformer/scripts/data_stats/0s_1s_freq.png", dpi=150)



import json
import re
import matplotlib.pyplot as plt
from collections import Counter

# File name

jsonl_name = "/home/cccp/25m2125/VAMSI/RandD_1/two_layer_transformer/data/train.jsonl"

# Regex to extract the sequence from the prompt
seq_pattern = re.compile(r"sequence:\s*(.*?)\s*\|", re.IGNORECASE)

# Collect all lengths
lengths = []

with open(jsonl_name, 'r', encoding='utf-8') as f:
    for line in f:
        record = json.loads(line)
        prompt = record['prompt']
        m = seq_pattern.search(prompt)
        if m:
            seq_txt = m.group(1)
            # Remove spaces and count digits
            seq_compact = seq_txt.replace(" ", "")
            lengths.append(len(seq_compact))

# Count frequencies
length_freq = Counter(lengths)

# Sort by length
sorted_lengths = sorted(length_freq.items())
x = [length for length, freq in sorted_lengths]
y = [freq for length, freq in sorted_lengths]

# Plot
plt.figure(figsize=(12, 6))
plt.plot(x, y, marker='o', linestyle='-', color='green')
plt.xlabel("Sequence Length")
plt.ylabel("Frequency")
plt.title("Frequency of Sequence Lengths in Dataset")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("data_stats/Seq_length_freq.png", dpi=150)

