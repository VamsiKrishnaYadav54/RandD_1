#!/bin/bash
#SBATCH --job-name=pe-heatmap
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --qos=a40
#SBATCH --mem=8G
#SBATCH -o outputs/runs/llama32-3b/pos_dist_llama.%j.out
#SBATCH -e outputs/runs/llama32-3b/pos_dist_llama.%j.err

# Activate environment
source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Offline flags (no internet on compute nodes)
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Args: <ckpt_dir> <out_png> [metric]
CKPT_DIR="${1:-outputs/runs/checkpoints/llama32-3b/checkpoint-60000}"
OUT_PNG="${2:-outputs/runs/checkpoints/llama32-3b/pos_dist_gpt2_ft.png}"
METRIC="${3:-euclidean}"   # or "cosine"

# Ensure output directory exists
mkdir -p "$(dirname "$OUT_PNG")"

# Run the analysis (CPU-only)
python training/pe_distance_heatmap.py "$CKPT_DIR" "$OUT_PNG" "$METRIC"





