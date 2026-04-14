#!/bin/bash
#SBATCH --job-name=eval-llama3b
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --qos=dgx
#SBATCH --mem=64G
#SBATCH -o outputs/runs/llama32-3b/binned-eval.%j.out
#SBATCH -e outputs/runs/llama32-3b/binned-eval.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

export WANDB_MODE=offline
export WANDB_PROJECT=counting
export WANDB_DIR=$PWD/wandb
mkdir -p "$WANDB_DIR" outputs/runs/llama32-3b

# CHANGED: restrict to a single GPU id
export CUDA_VISIBLE_DEVICES=0

CKPT_DIR="outputs/runs/checkpoints/llama32-3b/checkpoint-64000"
TEST_PATH="data/test.jsonl"
BIN_WIDTH=10

python training/new-eval-llama3b-binned.py "$CKPT_DIR" "$TEST_PATH" "$BIN_WIDTH"





