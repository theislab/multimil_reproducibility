"""
Cell-type level DA benchmark (Approach D) — real samples, real biology.

Runs one DA method on a real dataset. Ground truth = cell-type composition LFC
(disease vs healthy). Saves per-cell-type scores to data/ct_trial_{dataset}/{method}.tsv.

For multiMIL, saves BOTH attention score and bag-probability score as separate columns
(multimil_attn, multimil_bagprob) so both can be evaluated.

Usage:
    python cell_type_trial.py --method {meld|daseq|milo|multimil} --dataset {covid_pbmc|hlca|bcr_xl}

Datasets:
  covid_pbmc  — Wilk et al. 2020, COVID vs Healthy, 14 bags, ~3.2k cells/bag
  hlca        — HLCA, IPF vs Healthy, 134 bags, ~3.4k cells/bag
  bcr_xl      — Bodenmiller 2012, BCR-XL vs Reference, 16 bags (NEGATIVE CONTROL:
                stimulation experiment, no composition change → expect r≈0)
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import scanpy as sc
import warnings
warnings.filterwarnings('ignore')

from utils import get_embedding

# ── Dataset configs ────────────────────────────────────────────────────────────
DATASET_CONFIGS = {
    'covid_pbmc': {
        'path': 'data/real/covid_pbmc.h5ad',
        'use_rep': 'X_pca',
        'n_pcs': 50,
        'condition_key': 'Status',
        'sample_key': 'sample',
        'cell_type_key': 'cell_type',
        'disease_cond': 'COVID',
        'min_cells_per_ct': 50,
        'outdir': 'data/ct_trial',  # keep original path for backward compat
    },
    'hlca': {
        'path': (
            '/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya'
            '/multimil_reproducibility/pipeline_mil/data/pp'
            '/hlca_healthy_ipf_embed_balanced_final.h5ad'
        ),
        'use_rep': None,  # .X is already a 30-dim embedding in this file
        'n_pcs': None,
        'condition_key': 'lung_condition_coarse',
        'sample_key': 'sample',
        'cell_type_key': 'ann_level_3_label_final',
        'disease_cond': 'IPF',
        'min_cells_per_ct': 500,
        'outdir': 'data/ct_trial_hlca',
        # Pre-trained model (5-split CV, 94.1% bag accuracy) — avoids fresh-training
        # failure at 450k cells. adata_both has cell_attn ensemble across 5 splits.
        'pretrained_adata_path': (
            '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
            '/multiMIL_benchmark/data/multimil/hlca_healthy_ipf'
            '/52db3ba748_adata_both.h5ad'
        ),
        'pretrained_model_dir': (
            '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
            '/multiMIL_benchmark/data/multimil/hlca_healthy_ipf/52db3ba748'
        ),
    },
    'bcr_xl': {
        'path': 'data/real/bcr_xl.h5ad',
        'use_rep': 'X_arcsinh',
        'n_pcs': None,
        'condition_key': 'condition',
        'sample_key': 'sample',
        'cell_type_key': 'cell_type',
        'disease_cond': 'BCR-XL',
        'min_cells_per_ct': 50,
        'outdir': 'data/ct_trial_bcr_xl',
    },
    'levine32': {
        'path': 'data/real/levine32.h5ad',
        'use_rep': 'X_arcsinh',
        'n_pcs': None,
        'condition_key': 'condition',
        'sample_key': 'sample',
        'cell_type_key': 'cell_type',
        'disease_cond': 'C2',
        'min_cells_per_ct': 200,
        'exclude_cell_types': ['unassigned'],  # unannotated cells
        'outdir': 'data/ct_trial_levine32',
    },
    'human_pancreas': {
        'path': 'data/real/human_pancreas.h5ad',
        'use_rep': 'X_pca',
        'n_pcs': 50,
        'condition_key': 'condition',
        'sample_key': 'sample',
        'cell_type_key': 'cell_type',
        'disease_cond': 'C2',
        'min_cells_per_ct': 20,
        'exclude_cell_types': ['nan', 'unclassified cell', 'unclassified endocrine cell'],
        'outdir': 'data/ct_trial_human_pancreas',
    },
    'pbmc_wilk': {
        # Full Wilk et al. COVID PBMC from multiMIL paper (215k cells, 38 bags)
        # .X is already a 30-dim embedding (same as HLCA format)
        'path': (
            '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
            '/multiMIL_benchmark/data/multimil/pbmc_covid_3cond'
            '/02e6ed8218_adata_both.h5ad'
        ),
        'use_rep': None,
        'n_pcs': None,
        'condition_key': 'Status',
        'sample_key': 'patient_id',
        'cell_type_key': 'full_clustering',
        'disease_cond': 'Covid',
        'min_cells_per_ct': 200,
        'outdir': 'data/ct_trial_pbmc_wilk',
    },
    'compsim': {
        'path': 'data/synthetic/compsim_s0.h5ad',
        'use_rep': 'X_pca',
        'n_pcs': None,
        'condition_key': 'condition',
        'sample_key': 'sample',
        'cell_type_key': 'cell_type',
        'disease_cond': 'C2',
        'min_cells_per_ct': 10,
        'outdir': 'data/ct_trial_compsim',
    },
}

parser = argparse.ArgumentParser()
parser.add_argument('--method', required=True,
                    choices=['meld', 'daseq', 'milo', 'multimil'])
parser.add_argument('--dataset', required=True,
                    choices=list(DATASET_CONFIGS.keys()),
                    help='Dataset to run. compsim requires generate_compsim.py to have run first.')
parser.add_argument('--data_path', default=None,
                    help='Override the dataset path (e.g. for compsim FC/seed variants).')
parser.add_argument('--outdir', default=None,
                    help='Override the output directory.')
parser.add_argument('--bootstrap_seed', type=int, default=None,
                    help='If set, resample samples within each condition with replacement '
                         '(bootstrap replicate). Applies to MELD/DAseq/Milo; '
                         'multiMIL uses --multimil_seed instead.')
parser.add_argument('--multimil_seed', type=int, default=None,
                    help='Random seed for multiMIL training to estimate training variance. '
                         'If set, overrides PyTorch/NumPy global seeds before training.')
# ── Method hyperparameter overrides (for parameter sensitivity sweep) ─────────
parser.add_argument('--meld_beta', type=float, default=67,
                    help='MELD bandwidth β (default 67). Sweep [30, 67, 150].')
parser.add_argument('--milo_k', type=int, default=30,
                    help='Milo kNN k (default 30). Sweep [20, 30, 50].')
parser.add_argument('--multimil_lr', type=float, default=1e-4,
                    help='multiMIL learning rate (default 1e-4). Sweep [5e-5, 1e-4, 5e-4].')
parser.add_argument('--multimil_epochs', type=int, default=200,
                    help='multiMIL max_epochs (default 200).')
args = parser.parse_args()
METHOD  = args.method
DATASET = args.dataset

cfg = DATASET_CONFIGS[DATASET].copy()
if args.data_path:
    cfg['path'] = args.data_path
if args.outdir:
    cfg['outdir'] = args.outdir

BENCHMARK_DIR = '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark'
os.chdir(BENCHMARK_DIR)
os.makedirs(cfg['outdir'], exist_ok=True)

condition_key = cfg['condition_key']
sample_key    = cfg['sample_key']
cell_type_key = cfg['cell_type_key']
disease_cond  = cfg['disease_cond']

print(f"=== {METHOD} on {DATASET} ===", flush=True)
print(f"Loading {DATASET}...", flush=True)
adata = sc.read_h5ad(cfg['path'])
print(f"  {adata.n_obs} cells, {adata.obs[sample_key].nunique()} samples", flush=True)
print(f"  conditions: {sorted(adata.obs[condition_key].unique().tolist())}", flush=True)

# ── Bootstrap resampling (for MELD/DAseq/Milo variance estimation) ────────────
# Uses leave-one-out subsampling per condition (no copy/concat → memory-efficient).
# Each seed drops a different sample per condition, giving 3 slightly different subsets.
if args.bootstrap_seed is not None and METHOD != 'multimil':
    rng_boot = np.random.default_rng(args.bootstrap_seed)
    keep_obs = []
    for cond in sorted(adata.obs[condition_key].unique()):
        cond_mask = adata.obs[condition_key] == cond
        samps = adata.obs[sample_key][cond_mask].unique()
        n_keep = max(len(samps) - 1, 1)  # drop 1 sample per condition
        chosen = rng_boot.choice(samps, size=n_keep, replace=False)
        chosen_set = set(chosen)
        keep_obs.extend(
            adata.obs.index[cond_mask & adata.obs[sample_key].isin(chosen_set)].tolist()
        )
    adata = adata[keep_obs]   # view — no copy, memory-efficient
    print(f"  Bootstrap seed={args.bootstrap_seed}: dropped 1 sample/condition, "
          f"{adata.obs[sample_key].nunique()} samples, {adata.n_obs} cells", flush=True)

# ── Build embedding matrix ────────────────────────────────────────────────────
X = get_embedding(adata, cfg['use_rep'], cfg['n_pcs']).astype('float32')

# ── Ground truth: composition LFC ─────────────────────────────────────────────
comp = adata.obs.groupby([condition_key, cell_type_key]).size().unstack(fill_value=0)
frac = comp.div(comp.sum(axis=1), axis=0)
ref_conds = [c for c in frac.index if c != disease_cond]
gt_lfc = (
    np.log2(frac.loc[disease_cond] + 1e-6)
    - np.log2(frac.loc[ref_conds].mean() + 1e-6)
)

# Filter rare and excluded cell types
ct_counts = adata.obs[cell_type_key].value_counts()
keep_cts = ct_counts[ct_counts >= cfg['min_cells_per_ct']].index
exclude = cfg.get('exclude_cell_types', [])
if exclude:
    keep_cts = keep_cts[~keep_cts.isin(exclude)]
gt_lfc = gt_lfc.reindex(keep_cts).dropna()
print(f"  {len(gt_lfc)} cell types (>= {cfg['min_cells_per_ct']} cells):", flush=True)
print(gt_lfc.sort_values(ascending=False).to_string())

# ── Score direction: positive = disease-enriched ──────────────────────────────
# All methods give positive scores for the last condition alphabetically (C2).
# If disease_cond is NOT C2, negate to align direction.
conditions_sorted = sorted(adata.obs[condition_key].unique().tolist())
should_negate = (disease_cond != conditions_sorted[-1])
print(f"  C2 (alphabetically last) = '{conditions_sorted[-1]}', "
      f"disease = '{disease_cond}', negate = {should_negate}", flush=True)

cell_types = adata.obs[cell_type_key].values

# ── Run method ────────────────────────────────────────────────────────────────
params_multimil = {'max_epochs': args.multimil_epochs,
                   'learning_rate': args.multimil_lr,
                   'batch_size': 256}

# Set random seeds before multiMIL training when --multimil_seed is given
if args.multimil_seed is not None and METHOD == 'multimil':
    import random
    random.seed(args.multimil_seed)
    np.random.seed(args.multimil_seed)
    try:
        import torch
        torch.manual_seed(args.multimil_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.multimil_seed)
    except ImportError:
        pass
    print(f"  multiMIL training seed set to {args.multimil_seed}", flush=True)

if METHOD == 'meld':
    from run_meld import get_cell_scores
    raw = get_cell_scores(adata, X, condition_key, sample_key,
                          {'knn': 30, 'beta': args.meld_beta, 'n_jobs': 8})

elif METHOD == 'daseq':
    from run_daseq import get_cell_scores
    raw = get_cell_scores(adata, X, condition_key, sample_key,
                          {'k_list': [10, 20, 30, 40, 50], 'n_jobs': 8})

elif METHOD == 'milo':
    from run_milo import get_cell_scores
    raw = get_cell_scores(adata, X, condition_key, sample_key,
                          {'k': args.milo_k, 'prop': 0.1, 'n_jobs': 8})

elif METHOD == 'multimil':
    pretrained_adata = cfg.get('pretrained_adata_path')
    pretrained_dir   = cfg.get('pretrained_model_dir')
    if pretrained_adata and pretrained_dir:
        print(f"  Using pre-trained multiMIL model (avoids fresh-training at scale).",
              flush=True)
        from run_multimil import get_both_scores_pretrained
        raw_attn, raw_bagprob = get_both_scores_pretrained(
            adata, condition_key, sample_key, pretrained_adata, pretrained_dir)
    else:
        from run_multimil import get_both_scores
        raw_attn, raw_bagprob = get_both_scores(
            adata, X, condition_key, sample_key, params_multimil)

# ── Compute and save per-cell-type scores ─────────────────────────────────────
out = pd.DataFrame({'gt_lfc': gt_lfc})

if METHOD == 'multimil':
    for score_name, raw_scores in [('multimil_attn', raw_attn),
                                    ('multimil_bagprob', raw_bagprob)]:
        if raw_scores is None:
            print(f"  {score_name}: not available, skipping.", flush=True)
            continue
        scores = -np.array(raw_scores, dtype=float) if should_negate else np.array(raw_scores, dtype=float)
        ct_scores = pd.Series(
            {ct: scores[cell_types == ct].mean()
             for ct in gt_lfc.index if (cell_types == ct).any()},
            name=score_name,
        )
        out[score_name] = ct_scores
        print(f"\nPer-cell-type scores ({score_name}, sorted):", flush=True)
        print(ct_scores.sort_values(ascending=False).to_string())
else:
    scores = -np.array(raw, dtype=float) if should_negate else np.array(raw, dtype=float)
    ct_scores = pd.Series(
        {ct: scores[cell_types == ct].mean()
         for ct in gt_lfc.index if (cell_types == ct).any()},
        name=METHOD,
    )
    out[METHOD] = ct_scores
    print(f"\nPer-cell-type scores ({METHOD}, sorted):", flush=True)
    print(ct_scores.sort_values(ascending=False).to_string())

out.index.name = 'cell_type'
outfile = f"{cfg['outdir']}/{METHOD}.tsv"
out.to_csv(outfile, sep='\t')
print(f"\nSaved to {outfile}", flush=True)
