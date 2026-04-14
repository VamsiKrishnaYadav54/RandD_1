#!/bin/bash
#SBATCH --job-name=gpt2-ft
#SBATCH --partition=dgx
#SBATCH --gres=gpu:4
#SBATCH --time=6-00:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --qos=dgx
#SBATCH --mem=128G
#SBATCH -o outputs/runs/gpt2/ft.%j.out
#SBATCH -e outputs/runs/gpt2/ft.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# W&B offline logging (stored locally; you can wandb sync later)
export WANDB_MODE=offline
export WANDB_PROJECT=counting
export WANDB_DIR=$PWD/wandb
mkdir -p "$WANDB_DIR"

# NCCL recommendations for single-node, NVLink DGX
export NCCL_DEBUG=warn
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=NVL
export OMP_NUM_THREADS=8
# export CUDA_VISIBLE_DEVICES=0,1,2,3

# DDP rendezvous: choose a free port
export MASTER_PORT=29527

# Launch 4 processes (1 per GPU)
# srun python -m torch.distributed.run --nproc_per_node=4 training/finetune_gpt2_prompt_completion.py

torchrun --nproc_per_node=4 --master_port="${MASTER_PORT}" training/finetune_gpt2_prompt_completion.py
