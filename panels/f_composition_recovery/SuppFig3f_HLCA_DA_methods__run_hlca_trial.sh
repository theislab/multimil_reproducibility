#!/bin/bash
# Approach D on HLCA (Healthy vs IPF, 134 bags, ~450k cells).
# Ground truth: composition LFC per cell type. multiMIL saves BOTH attn and bagprob scores.
# Run from build node: bash run_hlca_trial.sh

set -euo pipefail

BENCHMARK_DIR=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark
PYTHON=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/bin/python
LOGDIR=${BENCHMARK_DIR}/logs

mkdir -p "${LOGDIR}" "${BENCHMARK_DIR}/data/ct_trial_hlca"

WRAP_PREFIX="
set -euo pipefail
cd ${BENCHMARK_DIR}
source /home/icb/julia.beckmann/tools/apps/miniconda/etc/profile.d/conda.sh
conda activate da_benchmark_py
export LD_LIBRARY_PATH=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=\$SLURM_CPUS_PER_TASK
"

MAIL_ARGS="--mail-type=END,FAIL"

echo "=== HLCA Approach D trial at $(date) ==="

for METHOD in meld daseq; do
    JOB=$(sbatch --parsable \
        --job-name="hlca_${METHOD}" --partition=cpu_p --qos=cpu_normal \
        --time=24:00:00 --mem=80G --cpus-per-task=8 \
        --output="${LOGDIR}/hlca_${METHOD}_%j.out" \
        --error="${LOGDIR}/hlca_${METHOD}_%j.err" \
        ${MAIL_ARGS} \
        --wrap="${WRAP_PREFIX}${PYTHON} scripts/cell_type_trial.py --method ${METHOD} --dataset hlca")
    echo "  ${METHOD} → job ${JOB}"
done

JOB=$(sbatch --parsable \
    --job-name="hlca_milo" --partition=cpu_p --qos=cpu_normal \
    --time=24:00:00 --mem=160G --cpus-per-task=8 \
    --output="${LOGDIR}/hlca_milo_%j.out" \
    --error="${LOGDIR}/hlca_milo_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${WRAP_PREFIX}${PYTHON} scripts/cell_type_trial.py --method milo --dataset hlca")
echo "  milo → job ${JOB}"

JOB=$(sbatch --parsable \
    --job-name="hlca_multimil" --partition=gpu_p --qos=gpu_normal \
    --gres=gpu:1 --time=12:00:00 --mem=40G --cpus-per-task=8 \
    --output="${LOGDIR}/hlca_multimil_%j.out" \
    --error="${LOGDIR}/hlca_multimil_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${WRAP_PREFIX}${PYTHON} scripts/cell_type_trial.py --method multimil --dataset hlca")
echo "  multimil → job ${JOB}"

echo ""
echo "Monitor: squeue -u $USER"
echo "Summary once done: ${PYTHON} scripts/cell_type_trial_summary.py --dataset hlca"
