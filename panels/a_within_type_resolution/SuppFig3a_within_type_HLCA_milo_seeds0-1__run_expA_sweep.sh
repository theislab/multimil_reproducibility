#!/bin/bash
# Experiment A — Leiden resolution sweep + top-K parameter sweep
# Run from build/login node: bash run_expA_sweep.sh

set -euo pipefail

BENCHMARK_DIR=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark
PYTHON=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/bin/python
LOGDIR=${BENCHMARK_DIR}/logs

mkdir -p "${LOGDIR}"

WRAP_PREFIX="
set -euo pipefail
cd ${BENCHMARK_DIR}
source /home/icb/julia.beckmann/tools/apps/miniconda/etc/profile.d/conda.sh
conda activate da_benchmark_py
export LD_LIBRARY_PATH=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=\$SLURM_CPUS_PER_TASK
"

MAIL="--mail-type=END,FAIL"

echo "=== Experiment A resolution + top-K sweep at $(date) ==="

# ── Job 1: HLCA meld + daseq — new resolutions 0.5 and 2.0 ──────────────────
WRAP1="${WRAP_PREFIX}
for METHOD in meld daseq; do
  for RES in 0.5 2.0; do
    for SEED in 42 0 1; do
      OUT=${BENCHMARK_DIR}/data/within_type/\${METHOD}_hlca_s\${SEED}_lr\${RES}_within_r.tsv
      if [[ -f \"\$OUT\" ]]; then echo \"Skipping \$METHOD lr=\$RES seed=\$SEED\"; continue; fi
      echo \"=== \$METHOD | hlca | lr=\$RES | seed=\$SEED ===\" && \\
      ${PYTHON} scripts/within_type_benchmark.py --method \$METHOD --dataset hlca \\
          --leiden_resolution \$RES --leiden_seed \$SEED \\
      || echo \"FAILED: \$METHOD lr=\$RES seed=\$SEED\"
    done
  done
done
"

JOB1=$(sbatch --parsable \
    --job-name="expA_hlca_md" --partition=cpu_p --qos=cpu_normal \
    --time=24:00:00 --mem=64G --cpus-per-task=8 \
    --output="${LOGDIR}/expA_hlca_md_%j.out" \
    --error="${LOGDIR}/expA_hlca_md_%j.err" \
    ${MAIL} \
    --wrap="${WRAP1}")
echo "  HLCA meld+daseq → job ${JOB1}"

# ── Job 2: HLCA milo + multimil ──────────────────────────────────────────────
WRAP2="${WRAP_PREFIX}
for SEED in 42 0 1; do
  for RES in 0.5 1.0 2.0; do
    OUT=${BENCHMARK_DIR}/data/within_type/milo_hlca_s\${SEED}_lr\${RES}_within_r.tsv
    if [[ -f \"\$OUT\" ]]; then echo \"Skipping milo lr=\$RES seed=\$SEED\"; continue; fi
    echo \"=== milo | hlca | lr=\$RES | seed=\$SEED ===\" && \\
    ${PYTHON} scripts/within_type_benchmark.py --method milo --dataset hlca \\
        --leiden_resolution \$RES --leiden_seed \$SEED \\
    || echo \"FAILED: milo lr=\$RES seed=\$SEED\"
  done
done
for SEED in 42 0 1; do
  for RES in 0.5 1.0 2.0; do
    OUT=${BENCHMARK_DIR}/data/within_type/multimil_hlca_s\${SEED}_lr\${RES}_within_r.tsv
    if [[ -f \"\$OUT\" ]]; then echo \"Skipping multimil lr=\$RES seed=\$SEED\"; continue; fi
    echo \"=== multimil | hlca | lr=\$RES | seed=\$SEED ===\" && \\
    ${PYTHON} scripts/within_type_benchmark.py --method multimil --dataset hlca \\
        --leiden_resolution \$RES --leiden_seed \$SEED \\
    || echo \"FAILED: multimil lr=\$RES seed=\$SEED\"
  done
done
"

JOB2=$(sbatch --parsable \
    --job-name="expA_hlca_mm" --partition=cpu_p --qos=cpu_normal \
    --time=24:00:00 --mem=64G --cpus-per-task=8 \
    --output="${LOGDIR}/expA_hlca_mm_%j.out" \
    --error="${LOGDIR}/expA_hlca_mm_%j.err" \
    ${MAIL} \
    --wrap="${WRAP2}")
echo "  HLCA milo+multimil → job ${JOB2}"

# ── Job 3: covid_pbmc all methods ─────────────────────────────────────────────
WRAP3="${WRAP_PREFIX}
for METHOD in meld daseq milo; do
  for RES in 0.5 2.0; do
    for SEED in 0 1 2; do
      OUT=${BENCHMARK_DIR}/data/within_type/\${METHOD}_covid_pbmc_s\${SEED}_lr\${RES}_within_r.tsv
      if [[ -f \"\$OUT\" ]]; then echo \"Skipping \$METHOD lr=\$RES seed=\$SEED\"; continue; fi
      echo \"=== \$METHOD | covid_pbmc | lr=\$RES | seed=\$SEED ===\" && \\
      ${PYTHON} scripts/within_type_benchmark.py --method \$METHOD --dataset covid_pbmc \\
          --leiden_resolution \$RES --leiden_seed \$SEED \\
      || echo \"FAILED: \$METHOD lr=\$RES seed=\$SEED\"
    done
  done
done
for SEED in 0 1 2; do
  for RES in 0.5 1.0 2.0; do
    OUT=${BENCHMARK_DIR}/data/within_type/multimil_covid_pbmc_s\${SEED}_lr\${RES}_within_r.tsv
    if [[ -f \"\$OUT\" ]]; then echo \"Skipping multimil lr=\$RES seed=\$SEED\"; continue; fi
    echo \"=== multimil | covid_pbmc | lr=\$RES | seed=\$SEED ===\" && \\
    ${PYTHON} scripts/within_type_benchmark.py --method multimil --dataset covid_pbmc \\
        --leiden_resolution \$RES --leiden_seed \$SEED \\
    || echo \"FAILED: multimil lr=\$RES seed=\$SEED\"
  done
done
"

JOB3=$(sbatch --parsable \
    --job-name="expA_covid" --partition=cpu_p --qos=cpu_normal \
    --time=24:00:00 --mem=64G --cpus-per-task=8 \
    --output="${LOGDIR}/expA_covid_%j.out" \
    --error="${LOGDIR}/expA_covid_%j.err" \
    ${MAIL} \
    --wrap="${WRAP3}")
echo "  covid_pbmc all methods → job ${JOB3}"

echo ""
echo "Monitor: squeue -u \$USER"
