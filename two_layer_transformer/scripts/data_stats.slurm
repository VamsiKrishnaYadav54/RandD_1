#!/bin/bash
#SBATCH --job-name=data-stats
#SBATCH --output=data_stats/output.txt
#SBATCH --error=data_stats/error.txt
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --qos=a40

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

python data_stats.py
