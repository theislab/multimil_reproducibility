#!/bin/bash
# Replication runs:
#   1. Runtime/memory scaling benchmark (→ data/scaling_results_hlca_2.tsv)
#   2. BCR-XL cell-type composition recovery (→ data/ct_trial_bcr_xl_2/)
#      All 4 methods + 3 bootstrap seeds to confirm Milo failure is real.
# Run from login/build node: bash run_replication.sh

set -euo pipefail

BENCH=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark
PYTHON=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/bin/python
LOGDIR=${BENCH}/logs
MAIL="--mail-type=END,FAIL"

WRAP_PREFIX="
set -euo pipefail
cd ${BENCH}
source /home/icb/julia.beckmann/tools/apps/miniconda/etc/profile.d/conda.sh
conda activate da_benchmark_py
export LD_LIBRARY_PATH=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=\$SLURM_CPUS_PER_TASK
"

SIZES="1000 5000 10000 50000 100000 250000 500000 1000000"

# ── 1a. Scaling CPU (meld, daseq, milo × 8 sizes) ────────────────────────────
WRAP_SCALE_CPU="${WRAP_PREFIX}
for N in ${SIZES}; do
  for METHOD in meld daseq milo; do
    echo \"[scale2] \$METHOD n=\$N\" && \
    ${PYTHON} scripts/run_scaling_benchmark.py \
        --method \$METHOD --n_cells \$N --seed 0 \
        --outfile data/scaling_results_hlca_2.tsv \
    || echo \"FAILED: \$METHOD n=\$N\"
  done
done"

JOB_SCALE_CPU=$(sbatch --parsable \
    --partition=cpu_p --qos=cpu_normal --cpus-per-task=8 \
    --mem=350G --time=24:00:00 \
    --job-name="scale2_cpu" \
    --output="${LOGDIR}/scale2_cpu_%j.out" \
    --error="${LOGDIR}/scale2_cpu_%j.err" \
    ${MAIL} --wrap="${WRAP_SCALE_CPU}")
echo "  Scaling CPU (meld/daseq/milo) → job ${JOB_SCALE_CPU}"

# ── 1b. Scaling GPU (multimil × 8 sizes) ─────────────────────────────────────
WRAP_SCALE_GPU="${WRAP_PREFIX}
for N in ${SIZES}; do
  echo \"[scale2] multimil n=\$N\" && \
  ${PYTHON} scripts/run_scaling_benchmark.py \
      --method multimil --n_cells \$N --seed 0 \
      --outfile data/scaling_results_hlca_2.tsv \
  || echo \"FAILED: multimil n=\$N\"
done"

JOB_SCALE_GPU=$(sbatch --parsable \
    --partition=gpu_p --qos=gpu_normal --gres=gpu:1 --cpus-per-task=8 \
    --mem=80G --time=24:00:00 \
    --job-name="scale2_gpu" \
    --output="${LOGDIR}/scale2_gpu_%j.out" \
    --error="${LOGDIR}/scale2_gpu_%j.err" \
    ${MAIL} --wrap="${WRAP_SCALE_GPU}")
echo "  Scaling GPU (multimil) → job ${JOB_SCALE_GPU}"

# ── 2. BCR-XL replication (seed 0 + 3 bootstrap seeds, all 4 methods) ────────
# Run on CPU — multimil fresh training on 172k CyTOF cells (no GPU needed for
# small n=16 bags, but use GPU partition for multimil to be safe).
# Separate CPU and GPU jobs; bcr_xl has 172k cells × 16 bags.

WRAP_BCRXL_CPU="${WRAP_PREFIX}
OUTDIR2=${BENCH}/data/ct_trial_bcr_xl_2

# Seed 0 (no bootstrap)
for METHOD in meld daseq milo; do
  OUT=\${OUTDIR2}/\${METHOD}.tsv
  if [[ -f \"\$OUT\" ]]; then echo \"Skip \$METHOD seed0\"; continue; fi
  echo \"[bcr_xl2] \$METHOD seed=0\" && \
  ${PYTHON} scripts/cell_type_trial.py \
      --method \$METHOD --dataset bcr_xl --outdir \${OUTDIR2} \
  || echo \"FAILED: \$METHOD seed=0\"
done

# Bootstrap seeds 0, 1, 2
for BOOT in 0 1 2; do
  for METHOD in meld daseq milo; do
    OUT=\${OUTDIR2}/boot\${BOOT}/\${METHOD}.tsv
    if [[ -f \"\$OUT\" ]]; then echo \"Skip \$METHOD boot\$BOOT\"; continue; fi
    echo \"[bcr_xl2] \$METHOD bootstrap=\$BOOT\" && \
    ${PYTHON} scripts/cell_type_trial.py \
        --method \$METHOD --dataset bcr_xl \
        --outdir \${OUTDIR2}/boot\${BOOT} \
        --bootstrap_seed \$BOOT \
    || echo \"FAILED: \$METHOD boot=\$BOOT\"
  done
done"

JOB_BCRXL_CPU=$(sbatch --parsable \
    --partition=cpu_p --qos=cpu_normal --cpus-per-task=8 \
    --mem=80G --time=12:00:00 \
    --job-name="bcrxl2_cpu" \
    --output="${LOGDIR}/bcrxl2_cpu_%j.out" \
    --error="${LOGDIR}/bcrxl2_cpu_%j.err" \
    ${MAIL} --wrap="${WRAP_BCRXL_CPU}")
echo "  BCR-XL CPU (meld/daseq/milo, seed0 + 3 boots) → job ${JOB_BCRXL_CPU}"

WRAP_BCRXL_GPU="${WRAP_PREFIX}
OUTDIR2=${BENCH}/data/ct_trial_bcr_xl_2

# Seed 0
OUT=\${OUTDIR2}/multimil.tsv
if [[ ! -f \"\$OUT\" ]]; then
  echo \"[bcr_xl2] multimil seed=0\" && \
  ${PYTHON} scripts/cell_type_trial.py \
      --method multimil --dataset bcr_xl --outdir \${OUTDIR2} \
  || echo \"FAILED: multimil seed=0\"
fi

# Bootstrap seeds 0, 1, 2
for BOOT in 0 1 2; do
  OUT=\${OUTDIR2}/boot\${BOOT}/multimil.tsv
  if [[ -f \"\$OUT\" ]]; then echo \"Skip multimil boot\$BOOT\"; continue; fi
  echo \"[bcr_xl2] multimil bootstrap=\$BOOT\" && \
  ${PYTHON} scripts/cell_type_trial.py \
      --method multimil --dataset bcr_xl \
      --outdir \${OUTDIR2}/boot\${BOOT} \
      --bootstrap_seed \$BOOT \
  || echo \"FAILED: multimil boot=\$BOOT\"
done"

JOB_BCRXL_GPU=$(sbatch --parsable \
    --partition=gpu_p --qos=gpu_normal --gres=gpu:1 --cpus-per-task=8 \
    --mem=40G --time=6:00:00 \
    --job-name="bcrxl2_gpu" \
    --output="${LOGDIR}/bcrxl2_gpu_%j.out" \
    --error="${LOGDIR}/bcrxl2_gpu_%j.err" \
    ${MAIL} --wrap="${WRAP_BCRXL_GPU}")
echo "  BCR-XL GPU (multimil, seed0 + 3 boots) → job ${JOB_BCRXL_GPU}"
