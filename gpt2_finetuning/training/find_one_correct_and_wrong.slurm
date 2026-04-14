#!/bin/bash
#SBATCH --job-name=att-gpt2
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --qos=a40
#SBATCH --mem=8G
#SBATCH -o outputs/runs/gpt2/cw-example.%j.out
#SBATCH -e outputs/runs/gpt2/cw-example.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Hard offline flags
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Inputs (edit if needed)
CKPT_DIR="outputs/runs/checkpoints/gpt2/checkpoint-117000"
TEST_PATH="data/test.jsonl"
BIN_WIDTH=10   # set 5 or 10

# Run evaluation (script name must match your file, e.g., training/new-eval.py)
# python training/.py "$CKPT_DIR" "$TEST_PATH" "$BIN_WIDTH"

python training/find_one_correct_and_wrong.py \
  outputs/runs/checkpoints/gpt2/checkpoint-117000 \
  data/test.jsonl \
  analysis/gpt2_one_correct_wrong.jsonl \
  10
