#!/bin/bash
# Real-dataset scale-up — bootstrap replicates + multiMIL training seeds
#
# Goal: match Yi et al. benchmark scale with variance estimates on real datasets.
#
# CPU job (bootstrap for MELD/DAseq/Milo):
#   Bootstrap seeds B=0,1,2 on all 5 real datasets. Resamples bags within
#   conditions with replacement (bootstrap replicate).
#   → 5 datasets × 3 methods × 3 bootstrap seeds = 45 runs
#   → data/ct_trial{suffix}/boot{B}/{method}.tsv
#
# GPU job (multiMIL training seeds for fresh-training datasets):
#   covid_pbmc, bcr_xl, levine32 — seed 0 is the existing baseline run.
#   Seeds 1 and 2 give training variance estimate.
#   → data/ct_trial{suffix}/seed{S}/multimil.tsv
#   HLCA and pbmc_wilk are excluded: they use pre-trained models (134/38 bags
#   gives stable single results; retraining is not feasible at 450k cells).
#
# Output dir convention (must match scripts/real_dataset_summary.py):
#   covid_pbmc  → data/ct_trial/            (original path, backward compat)
#   bcr_xl      → data/ct_trial_bcr_xl/
#   hlca        → data/ct_trial_hlca/
#   levine32    → data/ct_trial_levine32/
#   pbmc_wilk   → data/ct_trial_pbmc_wilk/
#
# Total: 1 CPU job + 1 GPU job (dep afterok:CPU)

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

# ── Dataset key → outdir suffix mapping ───────────────────────────────────────
declare -A OUTDIR_SUFFIX
OUTDIR_SUFFIX[covid_pbmc]=""
OUTDIR_SUFFIX[bcr_xl]="_bcr_xl"
OUTDIR_SUFFIX[hlca]="_hlca"
OUTDIR_SUFFIX[levine32]="_levine32"
OUTDIR_SUFFIX[pbmc_wilk]="_pbmc_wilk"

REAL_DATASETS=(covid_pbmc bcr_xl hlca levine32 pbmc_wilk)
BOOTSTRAP_SEEDS=(0 1 2)

# multiMIL training seeds (only fresh-training datasets; seed 0 already done)
MULTIMIL_DATASETS=(covid_pbmc bcr_xl levine32)
MULTIMIL_SEEDS=(1 2)

# ── Create output directories ─────────────────────────────────────────────────
for DS in "${REAL_DATASETS[@]}"; do
    SFXDIR="${BENCHMARK_DIR}/data/ct_trial${OUTDIR_SUFFIX[$DS]}"
    for B in "${BOOTSTRAP_SEEDS[@]}"; do
        mkdir -p "${SFXDIR}/boot${B}"
    done
done
for DS in "${MULTIMIL_DATASETS[@]}"; do
    SFXDIR="${BENCHMARK_DIR}/data/ct_trial${OUTDIR_SUFFIX[$DS]}"
    for S in "${MULTIMIL_SEEDS[@]}"; do
        mkdir -p "${SFXDIR}/seed${S}"
    done
done

# ── CPU wrap: bootstrap for MELD/DAseq/Milo ───────────────────────────────────
CPU_WRAP="${WRAP_PREFIX}"$'\n'
NRUNS=$(( ${#REAL_DATASETS[@]} * ${#BOOTSTRAP_SEEDS[@]} * 3 ))
I=0
for DS in "${REAL_DATASETS[@]}"; do
    OUTBASE="data/ct_trial${OUTDIR_SUFFIX[$DS]}"
    for B in "${BOOTSTRAP_SEEDS[@]}"; do
        for METHOD in meld daseq milo; do
            I=$((I+1))
            CPU_WRAP+="
echo '[${I}/${NRUNS}] ${METHOD} ${DS} boot${B}'
${PYTHON} scripts/cell_type_trial.py --method ${METHOD} --dataset ${DS} \
    --bootstrap_seed ${B} --outdir ${OUTBASE}/boot${B}"
        done
    done
done
CPU_WRAP+="
echo '[CPU] Bootstrap done'"

# ── GPU wrap: multiMIL training seeds ─────────────────────────────────────────
GPU_WRAP="${WRAP_PREFIX}"$'\n'
NGPU=$(( ${#MULTIMIL_DATASETS[@]} * ${#MULTIMIL_SEEDS[@]} ))
J=0
for DS in "${MULTIMIL_DATASETS[@]}"; do
    OUTBASE="data/ct_trial${OUTDIR_SUFFIX[$DS]}"
    for S in "${MULTIMIL_SEEDS[@]}"; do
        J=$((J+1))
        GPU_WRAP+="
echo '[${J}/${NGPU}] multimil ${DS} seed${S}'
${PYTHON} scripts/cell_type_trial.py --method multimil --dataset ${DS} \
    --multimil_seed ${S} --outdir ${OUTBASE}/seed${S}"
    done
done
GPU_WRAP+="
echo '[GPU] multiMIL seed runs done'"

# ── Submit ────────────────────────────────────────────────────────────────────
CPU_JOB=$(sbatch --parsable \
    --job-name="real_boot_cpu" --partition=cpu_p --qos=cpu_normal \
    --time=20:00:00 --mem=160G --cpus-per-task=8 \
    --output="${LOGDIR}/real_boot_cpu_%j.out" \
    --error="${LOGDIR}/real_boot_cpu_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${CPU_WRAP}")

GPU_JOB=$(sbatch --parsable \
    --job-name="real_boot_gpu" --partition=gpu_p --qos=gpu_normal \
    --gres=gpu:1 \
    --dependency=afterok:${CPU_JOB} \
    --time=08:00:00 --mem=60G --cpus-per-task=8 \
    --output="${LOGDIR}/real_boot_gpu_%j.out" \
    --error="${LOGDIR}/real_boot_gpu_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${GPU_WRAP}")

echo "=== Real dataset scale-up submitted ==="
echo "  CPU job (MELD/DAseq/Milo bootstrap, ${NRUNS} runs): ${CPU_JOB}"
echo "  GPU job (multiMIL seeds ${MULTIMIL_SEEDS[*]}, ${NGPU} runs, dep: ${CPU_JOB}): ${GPU_JOB}"
echo ""
echo "Results:"
echo "  Bootstrap → data/ct_trial{suffix}/boot{0,1,2}/{method}.tsv"
echo "  MultiMIL  → data/ct_trial{suffix}/seed{1,2}/multimil.tsv"
echo ""
echo "Summary when done: python scripts/real_dataset_summary.py"
