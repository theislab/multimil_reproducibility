#!/bin/bash
#SBATCH --job-name=multimil_pbmc
#SBATCH --output=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/multiMIL_benchmark/logs/pbmc_%j.out
#SBATCH --error=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/multiMIL_benchmark/logs/pbmc_%j.err
#SBATCH --time=24:00:00
#SBATCH --qos=gpu_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL

set -euo pipefail

BENCHMARK_DIR=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/multiMIL_benchmark

echo "Starting PBMC benchmark at $(date)"
echo "Running on node: $SLURMD_NODENAME"

source $(conda info --base)/etc/profile.d/conda.sh
conda activate multimil_benchmark
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}

cd $BENCHMARK_DIR
mkdir -p logs

snakemake \
    --snakefile Snakefile \
    --configfile config_pbmc.yaml \
    --until run_method \
    --jobs 1 \
    --rerun-incomplete \
    --keep-going \
    --nolock \
    --printshellcmds \
    2>&1 | tee logs/pbmc_$(date +%Y%m%d_%H%M%S).log

echo "PBMC benchmark finished at $(date)"
