#!/bin/bash
# Reviewer response analyses — all supplementary experiments.
# Run from build/login node: bash run_reviewer_analyses.sh

set -euo pipefail

BENCH=/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark
PYTHON=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/bin/python
LOGDIR=${BENCH}/logs

mkdir -p "${LOGDIR}"

WRAP_PREFIX="
set -euo pipefail
cd ${BENCH}
source /home/icb/julia.beckmann/tools/apps/miniconda/etc/profile.d/conda.sh
conda activate da_benchmark_py
export LD_LIBRARY_PATH=/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=\$SLURM_CPUS_PER_TASK
"

MAIL="--mail-type=END,FAIL"
CPU_ARGS="--partition=cpu_p --qos=cpu_normal --cpus-per-task=8"
GPU_ARGS="--partition=gpu_p --qos=gpu_normal --gres=gpu:1 --cpus-per-task=8"

echo "=== Reviewer response analyses at $(date) ==="

# ── A: Experiment C — verify mild vs healthy multiMIL ────────────────────────
# Data already exists; compute and print Spearman r for both comparisons.
JOB=$(sbatch --parsable ${CPU_ARGS} --mem=4G --time=00:10:00 \
    --job-name="expC_complete" \
    --output="${LOGDIR}/expC_complete_%j.out" \
    --error="${LOGDIR}/expC_complete_%j.err" \
    ${MAIL} \
    --wrap="${WRAP_PREFIX}
${PYTHON} - <<'PYEOF'
import pandas as pd
from scipy.stats import spearmanr
bench = '${BENCH}'
for comp in ['mild_vs_healthy', 'severe_vs_healthy']:
    for method_col in ['multimil_attn', 'meld', 'daseq', 'milo']:
        fname = f'{bench}/data/ct_trial_multicond/{comp}/multimil.tsv' if 'multimil' in method_col \
                else f'{bench}/data/ct_trial_multicond/{comp}/{method_col}.tsv'
        try:
            df = pd.read_csv(fname, sep='\t')
            col = method_col if method_col in df.columns else df.columns[-1]
            valid = df[['gt_lfc', col]].dropna()
            r, p = spearmanr(valid['gt_lfc'], valid[col])
            print(f'{comp} | {method_col}: r={r:.4f}  p={p:.4f}  n={len(valid)}')
        except Exception as e:
            print(f'{comp} | {method_col}: FAILED ({e})')
PYEOF
")
echo "  A (Exp C verify) → job ${JOB}"

# ── B: Check HLCA continuous clinical variables ───────────────────────────────
JOB=$(sbatch --parsable ${CPU_ARGS} --mem=32G --time=00:15:00 \
    --job-name="hlca_obs_check" \
    --output="${LOGDIR}/hlca_obs_check_%j.out" \
    --error="${LOGDIR}/hlca_obs_check_%j.err" \
    ${MAIL} \
    --wrap="${WRAP_PREFIX}
${PYTHON} - <<'PYEOF'
import anndata, pandas as pd, numpy as np
path = '/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya/multimil_reproducibility/pipeline_mil/data/pp/hlca_healthy_ipf_embed_balanced_final.h5ad'
adata = anndata.read_h5ad(path, backed='r')
print('=== All obs columns ===')
for col in adata.obs.columns:
    dtype = adata.obs[col].dtype
    n_unique = adata.obs[col].nunique()
    sample = adata.obs[col].iloc[:3].tolist()
    print(f'  {col:40s}  dtype={str(dtype):10s}  nunique={n_unique:6d}  sample={sample}')
print()
print('=== Potentially continuous (float, nunique > 10) ===')
for col in adata.obs.columns:
    if adata.obs[col].dtype in [float, 'float32', 'float64'] and adata.obs[col].nunique() > 10:
        mn, mx = adata.obs[col].min(), adata.obs[col].max()
        print(f'  {col}: [{mn:.3f}, {mx:.3f}]')
PYEOF
")
echo "  B (HLCA obs check) → job ${JOB}"

# ── C: Sample efficiency sweep — covid_pbmc, n_bags ∈ {3,5,7,10}, 3 seeds ────
# multimil on cpu (uses fresh training since covid has no pretrained model)
WRAP_SAMPEFF_CPU="${WRAP_PREFIX}
for METHOD in meld daseq milo; do
  for N in 3 5 7 10; do
    for SEED in 0 1 2; do
      OUT=${BENCH}/data/sample_efficiency/covid_pbmc_n\${N}_s\${SEED}/\${METHOD}.tsv
      if [[ -f \"\$OUT\" ]]; then echo \"Skip \$METHOD n=\$N s=\$SEED\"; continue; fi
      echo \"=== \$METHOD | covid_pbmc | n_bags=\$N | seed=\$SEED ===\" && \
      ${PYTHON} scripts/sample_efficiency.py --method \$METHOD --dataset covid_pbmc \
          --n_bags \$N --subsample_seed \$SEED \
      || echo \"FAILED: \$METHOD n=\$N s=\$SEED\"
    done
  done
done
"

JOB=$(sbatch --parsable ${CPU_ARGS} --mem=64G --time=24:00:00 \
    --job-name="sampeff_cpu" \
    --output="${LOGDIR}/sampeff_cpu_%j.out" \
    --error="${LOGDIR}/sampeff_cpu_%j.err" \
    ${MAIL} \
    --wrap="${WRAP_SAMPEFF_CPU}")
echo "  C (sample efficiency cpu: meld/daseq/milo) → job ${JOB}"

WRAP_SAMPEFF_GPU="${WRAP_PREFIX}
for N in 3 5 7 10; do
  for SEED in 0 1 2; do
    OUT=${BENCH}/data/sample_efficiency/covid_pbmc_n\${N}_s\${SEED}/multimil.tsv
    if [[ -f \"\$OUT\" ]]; then echo \"Skip multimil n=\$N s=\$SEED\"; continue; fi
    echo \"=== multimil | covid_pbmc | n_bags=\$N | seed=\$SEED ===\" && \
    ${PYTHON} scripts/sample_efficiency.py --method multimil --dataset covid_pbmc \
        --n_bags \$N --subsample_seed \$SEED \
    || echo \"FAILED: multimil n=\$N s=\$SEED\"
  done
done
"

JOB=$(sbatch --parsable ${GPU_ARGS} --mem=64G --time=24:00:00 \
    --job-name="sampeff_gpu" \
    --output="${LOGDIR}/sampeff_gpu_%j.out" \
    --error="${LOGDIR}/sampeff_gpu_%j.err" \
    ${MAIL} \
    --wrap="${WRAP_SAMPEFF_GPU}")
echo "  C (sample efficiency gpu: multimil) → job ${JOB}"

# ── E: Experiment B expansion — vary active_frac_C2 at fixed offset=2.0 ──────
# Generate synthetic data at frac=0.10 and frac=0.50 (0.30 already exists)
WRAP_EXPB="${WRAP_PREFIX}
for FRAC in 0.10 0.50; do
  FRACDIR=${BENCH}/data/synthetic_v2_frac\${FRAC}
  RESDIR=${BENCH}/data/subtype_auroc_frac\${FRAC}
  mkdir -p \$FRACDIR \$RESDIR
  for SEED in 0 1 2; do
    SYNTH=\${FRACDIR}/compsim_subtype_s\${SEED}_off2.0.h5ad
    if [[ ! -f \"\$SYNTH\" ]]; then
      echo \"Generating frac=\$FRAC seed=\$SEED\" && \
      ${PYTHON} scripts/generate_compsim_subtype.py --seed \$SEED \
          --sub_offset 2.0 --active_frac_c2 \$FRAC --outdir \$FRACDIR \
      || echo \"FAILED generate frac=\$FRAC seed=\$SEED\"
    fi
    echo \"=== subtype_auroc frac=\$FRAC seed=\$SEED ===\" && \
    ${PYTHON} scripts/subtype_auroc.py \
        --data_path \$SYNTH --seed \$SEED --outdir \$RESDIR \
    || echo \"FAILED subtype_auroc frac=\$FRAC seed=\$SEED\"
  done
done
"

JOB=$(sbatch --parsable ${CPU_ARGS} --mem=40G --time=12:00:00 \
    --job-name="expB_frac" \
    --output="${LOGDIR}/expB_frac_%j.out" \
    --error="${LOGDIR}/expB_frac_%j.err" \
    ${MAIL} \
    --wrap="${WRAP_EXPB}")
echo "  E (Exp B active_frac sweep) → job ${JOB}"

# ── G: Negative control — pseudo-condition split of Healthy covid_pbmc ────────
WRAP_NEGCTRL="${WRAP_PREFIX}
for SEED in 0 1 2; do
  echo \"=== negctrl seed=\$SEED ===\" && \
  ${PYTHON} scripts/negctrl_pseudocond.py --seed \$SEED \
  || echo \"FAILED: negctrl seed=\$SEED\"
done
"

JOB=$(sbatch --parsable ${CPU_ARGS} --mem=64G --time=12:00:00 \
    --job-name="negctrl_pseudo" \
    --output="${LOGDIR}/negctrl_pseudo_%j.out" \
    --error="${LOGDIR}/negctrl_pseudo_%j.err" \
    ${MAIL} \
    --wrap="${WRAP_NEGCTRL}")
echo "  G (negative control pseudo-cond) → job ${JOB}"

echo ""
echo "Monitor: squeue -u \$USER"
