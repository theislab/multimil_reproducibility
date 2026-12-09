#!/bin/bash
# Experiment C: Multi-condition benchmark — pbmc_wilk 3 conditions.
#
# Runs DA methods pairwise (each disease condition vs Healthy) and multiMIL
# jointly (single 3-cond pre-trained model). Demonstrates that multiMIL
# provides a unified multi-condition ranking without separate model runs.
#
# Step 0: detect condition values (short job, prints them to log)
# Step 1 CPU: meld, daseq, milo — all pairwise comparisons
# Step 2 GPU: multimil — joint 3-condition model
#
# Output: data/ct_trial_multicond/{comparison}/{method}.tsv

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

# ── CPU job: meld, daseq, milo (all pairwise) ─────────────────────────────────
CPU_WRAP="${WRAP_PREFIX}
echo '=== Detecting conditions ===' && ${PYTHON} scripts/multicond_trial.py --method detect
for METHOD in meld daseq milo; do
    echo \"[multicond] \${METHOD} — \$(date)\"
    ${PYTHON} scripts/multicond_trial.py --method \${METHOD}
done
echo '[multicond CPU] Done'"

CPU_JOB=$(sbatch --parsable \
    --job-name="multicond_cpu" --partition=cpu_p --qos=cpu_normal \
    --time=16:00:00 --mem=180G --cpus-per-task=8 \
    --output="${LOGDIR}/multicond_cpu_%j.out" \
    --error="${LOGDIR}/multicond_cpu_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${CPU_WRAP}")

echo "CPU multicond job (meld/daseq/milo, all pairwise): ${CPU_JOB}"

# ── GPU job: multiMIL (3-cond pre-trained model, no training needed) ──────────
GPU_WRAP="${WRAP_PREFIX}
echo '[multicond] multimil 3-cond — \$(date)'
${PYTHON} scripts/multicond_trial.py --method multimil
echo '[multicond GPU] Done'"

GPU_JOB=$(sbatch --parsable \
    --job-name="multicond_gpu" --partition=gpu_p --qos=gpu_normal \
    --gres=gpu:1 \
    --time=4:00:00 --mem=80G --cpus-per-task=4 \
    --output="${LOGDIR}/multicond_gpu_%j.out" \
    --error="${LOGDIR}/multicond_gpu_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${GPU_WRAP}")

echo "GPU multicond job (multimil 3-cond): ${GPU_JOB}"
echo ""
echo "Results when done: data/ct_trial_multicond/{comparison}/{method}.tsv"
echo "Check: data/ct_trial_multicond/*/meld.tsv (condition names printed in CPU log)"
