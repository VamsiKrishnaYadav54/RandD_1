#!/bin/bash
#SBATCH --job-name=test-ft-gpt2-50k-2
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --qos=a40
#SBATCH --mem=8G
#SBATCH -o outputs/runs/gpt2-50k-2/test_ft_gpt2.%j.out
#SBATCH -e outputs/runs/gpt2-50k-2/test_ft_gpt2.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Hard offline flags
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Test the final directory (it contains tokenizer+model files)
python training/test_infer_ft_counting.py outputs/runs/checkpoints/gpt2_50k-2/checkpoint-2000
