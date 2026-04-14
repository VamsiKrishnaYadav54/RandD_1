#!/bin/bash
#SBATCH --job-name=binned-eval-gpt2-1l
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --qos=a40
#SBATCH --mem=8G
#SBATCH -o outputs/runs/1layer/binned-eval.%j.out
#SBATCH -e outputs/runs/1layer/binned-eval.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Hard offline flags
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1


# W&B offline logging (sync later with `wandb sync ...`)
export WANDB_MODE=offline
export WANDB_PROJECT=counting
export WANDB_DIR=$PWD/wandb
mkdir -p "$WANDB_DIR"

# Inputs (edit if needed)
CKPT_DIR="outputs/runs/gpt2-1L/checkpoint-69000"
TEST_PATH="data/test.jsonl"
BIN_WIDTH=10   # set 5 or 10

# Run evaluation (script name must match your file, e.g., training/new-eval.py)
python training/new-eval-binned-1l.py "$CKPT_DIR" "$TEST_PATH" "$BIN_WIDTH"

