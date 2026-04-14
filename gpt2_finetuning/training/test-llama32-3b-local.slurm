#!/bin/bash
#SBATCH --job-name=test-llama
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --qos=a40
#SBATCH --mem=8G
#SBATCH -o outputs/runs/llama-test/test.%j.out
#SBATCH -e outputs/runs/llama-test/test.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Hard offline flags
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Test the final directory (it contains tokenizer+model files)
python training/test-llama32-3b-local.py
