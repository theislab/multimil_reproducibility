#!/bin/bash
#SBATCH --job-name=multimil_save_adata
#SBATCH --output=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/multiMIL_benchmark/logs/save_adata_%j.out
#SBATCH --error=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/multiMIL_benchmark/logs/save_adata_%j.err
#SBATCH --time=24:00:00
#SBATCH --qos=gpu_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL

set -euo pipefail

BENCHMARK_DIR=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/multiMIL_benchmark

echo "Starting save_anndata at $(date)"
echo "Running on node: $SLURMD_NODENAME"

source $(conda info --base)/etc/profile.d/conda.sh
conda activate multimil_benchmark
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}

cd $BENCHMARK_DIR
mkdir -p logs

snakemake \
    --snakefile Snakefile \
    --cores 1 \
    --jobs 1 \
    --rerun-incomplete \
    --nolock \
    --printshellcmds \
    data/reports/hlca_healthy_ipf/best_multimil.txt \
    data/reports/hlca_healthy_ipf/best_multimil_reg.txt \
    data/reports/pbmc_covid_3cond/best_multimil.txt \
    data/reports/pbmc_covid_3cond/best_multimil_reg.txt \
    2>&1 | tee logs/save_adata_$(date +%Y%m%d_%H%M%S).log

echo "save_anndata finished at $(date)"
