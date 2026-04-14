#!/bin/bash
#SBATCH --job-name=2layer-training
#SBATCH --partition=dgx
#SBATCH --gres=gpu:4
#SBATCH --time=6-00:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --qos=dgx
#SBATCH --mem=128G
#SBATCH -o outputs/runs/2layer/train.%j.out
#SBATCH -e outputs/runs/2layer/train.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Hugging Face offline (no internet on compute nodes)
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Weights & Biases offline logging (store locally; sync later from login node)
export WANDB_MODE=offline
export WANDB_PROJECT=counting
export WANDB_DIR=$PWD/wandb
export WANDB_RESUME=allow               # <-- ADDED: resume same run
export WANDB_RUN_ID=2L-transformer      # <-- ADDED: stable run id (matches .py run_name)

# Optional performance/stability
export TOKENIZERS_PARALLELISM=false     # <-- ADDED: reduce tokenizer thread contention
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # <-- ADDED: smoother VRAM growth

# NCCL settings for single-node DGX/NVLink
export NCCL_DEBUG=warn
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=NVL
export OMP_NUM_THREADS=8
export NCCL_ASYNC_ERROR_HANDLING=1      # <-- ADDED: avoid silent hangs
export NCCL_BLOCKING_WAIT=1             # <-- ADDED: propagate errors
export TORCH_NCCL_BLOCKING_WAIT=1       # <-- ADDED: blocking waits (clearer failures)

# Create output dirs
mkdir -p outputs/runs/2layer
mkdir -p "$WANDB_DIR"

# Launch 4 processes (one per GPU) on this node
# srun version (preferred on many SLURM clusters):
# srun python -m torch.distributed.run --nproc_per_node=4 training/counting_2layer_transformer.py

# torchrun version:
torchrun --nproc_per_node=4 training/counting_2layer_transformer.py




