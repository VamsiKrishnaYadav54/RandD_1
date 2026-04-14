#!/bin/bash
#SBATCH --job-name=viz-attn-1L
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --time=00:10:00
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -o outputs/runs/1layer/viz_attn_1L.%j.out
#SBATCH -e outputs/runs/1layer/viz_attn_1L.%j.err

# Env
source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Args: <ckpt_dir>
CKPT_DIR="${1:-outputs/runs/gpt2-1L/checkpoint-69000}"

# Ensure output directory exists
mkdir -p outputs/runs/gpt2-1L

# Run (CPU-only)
python training/viz_attn_1L.py "$CKPT_DIR"
