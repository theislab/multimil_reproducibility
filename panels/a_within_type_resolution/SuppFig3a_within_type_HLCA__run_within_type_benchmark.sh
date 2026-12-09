#!/bin/bash
# Experiment A: Within-cell-type resolution benchmark — HLCA.
#
# For each DA cell type (Macrophages, Fibroblasts, etc.), clusters within that
# type at fine resolution and measures how well each method's per-cell scores
# predict the within-type IPF enrichment (subcluster IPF fraction).
#
# CPU job: meld, daseq, milo (sequential over cell types)
# GPU job: multimil (loads pre-trained adata_both, no training needed)
#
# Output: data/within_type/{method}_within_r.tsv
#         data/within_type/{method}_subclusters.tsv

set -euo pipefail

BENCHMARK_DIR=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark
PYTHON=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/bin/python
LOGDIR=${BENCHMARK_DIR}/logs
MAIL_ARGS="--mail-type=END,FAIL"

mkdir -p "${LOGDIR}"

WRAP_PREFIX="set -euo pipefail
cd ${BENCHMARK_DIR}
source /home/icb/julia.beckmann/tools/apps/miniconda/etc/profile.d/conda.sh
conda activate da_benchmark_py
export LD_LIBRARY_PATH=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=\$SLURM_CPUS_PER_TASK"

# ── CPU job: meld, daseq, milo ────────────────────────────────────────────────
CPU_WRAP="${WRAP_PREFIX}
for METHOD in meld daseq milo; do
    echo \"[within_type] \${METHOD} — \$(date)\"
    ${PYTHON} scripts/within_type_benchmark.py --method \${METHOD}
done
echo '[within_type CPU] Done'"

CPU_JOB=$(sbatch --parsable \
    --job-name="within_type_cpu" --partition=cpu_p --qos=cpu_normal \
    --time=12:00:00 --mem=200G --cpus-per-task=8 \
    --output="${LOGDIR}/within_type_cpu_%j.out" \
    --error="${LOGDIR}/within_type_cpu_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${CPU_WRAP}")

echo "CPU job (meld/daseq/milo within-type): ${CPU_JOB}"

# ── GPU job: multimil (loads cell_attn from pre-trained adata_both) ───────────
GPU_WRAP="${WRAP_PREFIX}
echo '[within_type] multimil — \$(date)'
${PYTHON} scripts/within_type_benchmark.py --method multimil
echo '[within_type GPU] Done'"

GPU_JOB=$(sbatch --parsable \
    --job-name="within_type_gpu" --partition=gpu_p --qos=gpu_normal \
    --gres=gpu:1 \
    --time=4:00:00 --mem=80G --cpus-per-task=4 \
    --output="${LOGDIR}/within_type_gpu_%j.out" \
    --error="${LOGDIR}/within_type_gpu_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${GPU_WRAP}")

echo "GPU job (multimil within-type): ${GPU_JOB}"
echo ""
echo "Results when done: data/within_type/{method}_within_r.tsv"
