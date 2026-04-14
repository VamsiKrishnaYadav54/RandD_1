#!/bin/bash
#SBATCH --job-name=test-infer
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --qos=a40
#SBATCH --mem=8G
#SBATCH -o outputs/runs/1layer/test_infer.%j.out
#SBATCH -e outputs/runs/1layer/test_infer.%j.err


source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

python training/test_infer.py outputs/runs/gpt2-1L/checkpoint-69000
