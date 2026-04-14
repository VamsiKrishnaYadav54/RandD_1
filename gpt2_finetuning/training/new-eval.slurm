#!/bin/bash
#SBATCH --job-name=eval-ft-gpt2-new-eval
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --qos=a40
#SBATCH --mem=8G
#SBATCH -o outputs/runs/gpt2/new-eval.%j.out
#SBATCH -e outputs/runs/gpt2/new-eval.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Hard offline flags
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Test the final directory (it contains tokenizer+model files)
python training/new-eval.py outputs/runs/checkpoints/gpt2/checkpoint-117000 data/test.jsonl
