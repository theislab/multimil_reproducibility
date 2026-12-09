#!/bin/bash
# Session 19 follow-up: bootstrap replicates (boot0/1/2) of the bcr_xl Approach D
# rerun on the 24-marker-only embedding (data/real/bcr_xl_markers24.h5ad), to get
# variance estimates matching the Session 17 replication (which only ever ran
# bootstraps on the barcode-contaminated 35-channel embedding).
# seed0 (no bootstrap) already done — see data/ct_trial_bcr_xl_markers24/.
# Run from login/build node: bash run_bcr_xl_markers24_bootstrap.sh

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

mkdir -p "${LOGDIR}"

# ── CPU methods (meld, daseq, milo) × boot0/1/2 ──────────────────────────────
WRAP_CPU="${WRAP_PREFIX}
for BOOT in 0 1 2; do
  for METHOD in meld daseq milo; do
    OUT=${OUTDIR}/boot\${BOOT}/\${METHOD}.tsv
    if [[ -f \"\$OUT\" ]]; then echo \"Skip \$METHOD boot\$BOOT (exists)\"; continue; fi
    echo \"[bcr_xl_markers24] \$METHOD bootstrap=\$BOOT\" && \
    ${PYTHON} scripts/cell_type_trial.py \
        --method \$METHOD --dataset bcr_xl \
        --data_path ${DATA_PATH} \
        --outdir ${OUTDIR}/boot\${BOOT} \
        --bootstrap_seed \$BOOT \
    || echo \"FAILED: \$METHOD boot=\$BOOT\"
  done
done"

JOB_CPU=$(sbatch --parsable \
    --partition=cpu_p --qos=cpu_normal --cpus-per-task=8 \
    --mem=60G --time=03:00:00 \
    --job-name="bcrxl24boot_cpu" \
    --output="${LOGDIR}/bcrxl24boot_cpu_%j.out" \
    --error="${LOGDIR}/bcrxl24boot_cpu_%j.err" \
    ${MAIL} --wrap="${WRAP_CPU}")
echo "  CPU (meld/daseq/milo × boot0-2) → job ${JOB_CPU}"

# ── GPU method (multimil) × boot0/1/2 ────────────────────────────────────────
WRAP_GPU="${WRAP_PREFIX}
for BOOT in 0 1 2; do
  OUT=${OUTDIR}/boot\${BOOT}/multimil.tsv
  if [[ -f \"\$OUT\" ]]; then echo \"Skip multimil boot\$BOOT (exists)\"; continue; fi
  echo \"[bcr_xl_markers24] multimil bootstrap=\$BOOT\" && \
  ${PYTHON} scripts/cell_type_trial.py \
      --method multimil --dataset bcr_xl \
      --data_path ${DATA_PATH} \
      --outdir ${OUTDIR}/boot\${BOOT} \
      --bootstrap_seed \$BOOT \
  || echo \"FAILED: multimil boot=\$BOOT\"
done"

JOB_GPU=$(sbatch --parsable \
    --partition=gpu_p --qos=gpu_normal --gres=gpu:1 --cpus-per-task=8 \
    --mem=40G --time=01:30:00 \
    --job-name="bcrxl24boot_gpu" \
    --output="${LOGDIR}/bcrxl24boot_gpu_%j.out" \
    --error="${LOGDIR}/bcrxl24boot_gpu_%j.err" \
    ${MAIL} --wrap="${WRAP_GPU}")
echo "  GPU (multimil × boot0-2) → job ${JOB_GPU}"

echo ""
echo "Monitor: squeue -u $USER"
