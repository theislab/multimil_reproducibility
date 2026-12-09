#!/bin/bash
# Barcode-contamination check: rerun bcr_xl Approach D (cell_type_trial.py) on the
# 24-marker-only embedding (data/real/bcr_xl_markers24.h5ad, built by
# scripts/make_bcr_xl_markers_only.py) instead of the full 35-channel X_arcsinh,
# which includes Time, Cell_length, DNA-1/2, and the BC1-BC7 sample barcode.
# Results go to data/ct_trial_bcr_xl_markers24/ for comparison against the
# original data/ct_trial_bcr_xl/ (35-channel) numbers.
# Run from login/build node: bash run_bcr_xl_markers24.sh

set -euo pipefail

BENCH=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark
PYTHON=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/bin/python
LOGDIR=${BENCH}/logs
MAIL="--mail-type=END,FAIL"
DATA_PATH=${BENCH}/data/real/bcr_xl_markers24.h5ad
OUTDIR=${BENCH}/data/ct_trial_bcr_xl_markers24

WRAP_PREFIX="
set -euo pipefail
cd ${BENCH}
source /home/icb/julia.beckmann/tools/apps/miniconda/etc/profile.d/conda.sh
conda activate da_benchmark_py
export LD_LIBRARY_PATH=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=\$SLURM_CPUS_PER_TASK
"

mkdir -p "${LOGDIR}" "${OUTDIR}"

# ── CPU methods (meld, daseq, milo) ──────────────────────────────────────────
WRAP_CPU="${WRAP_PREFIX}
for METHOD in meld daseq milo; do
  echo \"[bcr_xl_markers24] \$METHOD\" && \
  ${PYTHON} scripts/cell_type_trial.py \
      --method \$METHOD --dataset bcr_xl \
      --data_path ${DATA_PATH} --outdir ${OUTDIR} \
  || echo \"FAILED: \$METHOD\"
done"

JOB_CPU=$(sbatch --parsable \
    --partition=cpu_p --qos=cpu_normal --cpus-per-task=8 \
    --mem=40G --time=01:00:00 \
    --job-name="bcrxl24_cpu" \
    --output="${LOGDIR}/bcrxl24_cpu_%j.out" \
    --error="${LOGDIR}/bcrxl24_cpu_%j.err" \
    ${MAIL} --wrap="${WRAP_CPU}")
echo "  CPU (meld/daseq/milo) → job ${JOB_CPU}"

# ── GPU method (multimil) ─────────────────────────────────────────────────────
WRAP_GPU="${WRAP_PREFIX}
echo \"[bcr_xl_markers24] multimil\" && \
${PYTHON} scripts/cell_type_trial.py \
    --method multimil --dataset bcr_xl \
    --data_path ${DATA_PATH} --outdir ${OUTDIR} \
|| echo \"FAILED: multimil\""

JOB_GPU=$(sbatch --parsable \
    --partition=gpu_p --qos=gpu_normal --gres=gpu:1 --cpus-per-task=8 \
    --mem=40G --time=02:00:00 \
    --job-name="bcrxl24_gpu" \
    --output="${LOGDIR}/bcrxl24_gpu_%j.out" \
    --error="${LOGDIR}/bcrxl24_gpu_%j.err" \
    ${MAIL} --wrap="${WRAP_GPU}")
echo "  GPU (multimil) → job ${JOB_GPU}"

echo ""
echo "Monitor: squeue -u $USER"
