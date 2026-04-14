#!/bin/bash
#SBATCH --job-name=1layer-training
#SBATCH --partition=dgx
#SBATCH --gres=gpu:4
#SBATCH --time=6-00:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --qos=dgx
#SBATCH --mem=128G
#SBATCH -o outputs/runs/1layer/train.%j.out
#SBATCH -e outputs/runs/1layer/train.%j.err


source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Hard offline flags
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Weights & Biases offline logging (store locally; sync later from login node)
export WANDB_MODE=offline
export WANDB_PROJECT=counting
export WANDB_DIR=$PWD/wandb


# Recommended NCCL settings for single-node multi-GPU
export NCCL_DEBUG=warn
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=NVL
export OMP_NUM_THREADS=8


mkdir -p outputs/runs/1layer
mkdir -p "$WANDB_DIR"

# Ensure each rank sees only its GPU if desired (optional)
# export CUDA_VISIBLE_DEVICES=0,1,2,3

# Launch 4 processes (one per GPU) on this node
# srun python -m torch.distributed.run --nproc_per_node=4 training/counting_1layer_transformer.py
torchrun --nproc_per_node=4 training/counting_1layer_transformer.py
