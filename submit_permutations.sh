#!/bin/bash
#SBATCH --job-name=multimil_perm
#SBATCH --output=/ictstr01/home/icb/julia.beckmann/code/multiMIL/permutation_results/slurm_%j.out
#SBATCH --error=/ictstr01/home/icb/julia.beckmann/code/multiMIL/permutation_results/slurm_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
# Uncomment to use a GPU instead (faster training):
##SBATCH --partition=gpu_p
##SBATCH --qos=gpu_normal
##SBATCH --gres=gpu:1

# ── run ───────────────────────────────────────────────────────────────────────
cd /ictstr01/home/icb/julia.beckmann/code/multiMIL

PYTHON=/home/icb/julia.beckmann/tools/apps/miniconda/envs/multimil_env/bin/python

$PYTHON run_permutations.py \
    --n_permutations 100 \
    --split_idx 0 \
    --max_epochs 50 \
    --lr 1e-4 \
    --batch_size 256 \
    --scoring gated_attn \
    --seed 42
