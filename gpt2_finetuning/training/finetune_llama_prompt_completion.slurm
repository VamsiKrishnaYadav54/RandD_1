#!/bin/bash
#SBATCH --job-name=llama32-3b-ft
#SBATCH --partition=dgx
#SBATCH --gres=gpu:4
#SBATCH --time=6-00:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --qos=dgx
#SBATCH --mem=128G
#SBATCH -o outputs/runs/llama32-3b/ft.%j.out
#SBATCH -e outputs/runs/llama32-3b/ft.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# W&B offline logging
export WANDB_MODE=offline
export WANDB_PROJECT=counting
export WANDB_DIR=$PWD/wandb
mkdir -p "$WANDB_DIR" outputs/runs/llama32-3b

# NCCL envs for DGX single-node
export NCCL_DEBUG=warn
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=NVL
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# TF32: optional throughput boost
export NVIDIA_TF32_OVERRIDE=1
export TF32=1
export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Rendezvous (avoid port collisions)
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$((29500 + RANDOM % 1000))

# Launch 4 processes (one per GPU)
torchrun --nproc_per_node=4 --master_port="${MASTER_PORT}" training/finetune_llama_prompt_completion.py

