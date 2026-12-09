#!/bin/bash
# Experiment B: Compsim with within-type sub-population injection.
#
# Generates synthetic datasets where CT01-active (30% of CT01 in C2, 5% in C1)
# is offset in PCA space. Tests whether methods can identify CT01-active within CT01
# beyond just identifying CT01 as a DA cell type.
#
# Three sub_offset values test separability: 0.5 (near-inseparable), 2.0 (default),
# 4.0 (easy) × 3 seeds = 9 CPU + 9 GPU runs (sequential).
#
# CPU: generate + meld/daseq/milo
# GPU: multimil (dep: CPU)
#
# Output: data/subtype_auroc/results.tsv

set -euo pipefail

BENCHMARK_DIR=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark
PYTHON=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/bin/python
LOGDIR=${BENCHMARK_DIR}/logs
MAIL_ARGS="--mail-type=END,FAIL"

mkdir -p "${LOGDIR}" "${BENCHMARK_DIR}/data/synthetic_v2" "${BENCHMARK_DIR}/data/subtype_auroc"

WRAP_PREFIX="set -euo pipefail
cd ${BENCHMARK_DIR}
source /home/icb/julia.beckmann/tools/apps/miniconda/etc/profile.d/conda.sh
conda activate da_benchmark_py
export LD_LIBRARY_PATH=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=\$SLURM_CPUS_PER_TASK"

OFFSETS="0.5 1.0 2.0 4.0"
SEEDS="0 1 2"

# ── CPU job: generate data + meld/daseq/milo ──────────────────────────────────
CPU_WRAP="${WRAP_PREFIX}
for OFFSET in ${OFFSETS}; do
    for SEED in ${SEEDS}; do
        echo \"[subtype] offset=\${OFFSET} seed=\${SEED} generate — \$(date)\"
        ${PYTHON} scripts/generate_compsim_subtype.py \\
            --seed \${SEED} --sub_offset \${OFFSET} --outdir data/synthetic_v2
        DATA=data/synthetic_v2/compsim_subtype_s\${SEED}_off\${OFFSET}.h5ad
        echo \"[subtype] offset=\${OFFSET} seed=\${SEED} cpu methods — \$(date)\"
        ${PYTHON} scripts/subtype_auroc.py --data_path \${DATA} --seed \${SEED} --outdir data/subtype_auroc
    done
done
echo '[subtype CPU] Done'"

CPU_JOB=$(sbatch --parsable \
    --job-name="subtype_cpu" --partition=cpu_p --qos=cpu_normal \
    --time=12:00:00 --mem=80G --cpus-per-task=8 \
    --output="${LOGDIR}/subtype_cpu_%j.out" \
    --error="${LOGDIR}/subtype_cpu_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${CPU_WRAP}")

echo "CPU subtype job (generate + meld/daseq/milo): ${CPU_JOB}"

# ── GPU job: multimil (after CPU) ─────────────────────────────────────────────
GPU_WRAP="${WRAP_PREFIX}
for OFFSET in ${OFFSETS}; do
    for SEED in ${SEEDS}; do
        DATA=data/synthetic_v2/compsim_subtype_s\${SEED}_off\${OFFSET}.h5ad
        if [ ! -f \"\${DATA}\" ]; then
            echo \"[subtype] Skipping \${DATA} (not found)\"
            continue
        fi
        echo \"[subtype] offset=\${OFFSET} seed=\${SEED} multimil — \$(date)\"
        ${PYTHON} scripts/subtype_auroc.py --data_path \${DATA} --seed \${SEED} --outdir data/subtype_auroc
    done
done
echo '[subtype GPU] Done'"

GPU_JOB=$(sbatch --parsable \
    --job-name="subtype_gpu" --partition=gpu_p --qos=gpu_normal \
    --gres=gpu:1 \
    --time=8:00:00 --mem=40G --cpus-per-task=4 \
    --dependency="afterok:${CPU_JOB}" \
    --output="${LOGDIR}/subtype_gpu_%j.out" \
    --error="${LOGDIR}/subtype_gpu_%j.err" \
    ${MAIL_ARGS} \
    --wrap="${GPU_WRAP}")

echo "GPU subtype job (multimil, dep: ${CPU_JOB}): ${GPU_JOB}"
echo ""
echo "Results when done: data/subtype_auroc/results.tsv"
echo "Key question: at offset=2.0, does multimil_attn AUROC > density method AUROC within CT01?"
