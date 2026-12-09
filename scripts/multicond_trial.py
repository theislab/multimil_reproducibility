"""
Experiment C: Multi-condition benchmark — pbmc_wilk 3 conditions.

Shows that DA methods require separate pairwise comparisons while multiMIL
handles all conditions jointly with a single model.

Setup:
  Dataset: pbmc_covid_3cond (215k cells, condition=Status_on_day_collection_summary)
  Conditions: auto-detected (expected: Healthy + 2 severity levels)

DA methods (MELD / DAseq / Milo):
  Run separately for each non-Healthy vs Healthy comparison.
  Save cell-type Spearman r and composition LFC for each pairwise comparison.

multiMIL:
  Load pre-trained 3-condition model (hash 02e6ed8218).
  Extract cell_attn and full_predictions (3-column bag probability).
  For each non-Healthy condition: use P(condition|bag) as per-cell score.
  Compute Spearman r vs composition LFC for that pairwise comparison.
  Demonstrates unified multi-condition scoring without separate model runs.

Usage:
    python scripts/multicond_trial.py --method meld
    python scripts/multicond_trial.py --method multimil [--pairwise severe]

Output: data/ct_trial_multicond/{comparison}/{method}.tsv
        where comparison is e.g. 'severe_vs_healthy', 'mild_vs_healthy'
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from utils import get_embedding

BENCHMARK_DIR = '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark'
os.chdir(BENCHMARK_DIR)

ADATA_PATH = (
    '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
    '/multiMIL_benchmark/data/multimil/pbmc_covid_3cond'
    '/02e6ed8218_adata_both.h5ad'
)
PRETRAINED_MODEL_DIR = (
    '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
    '/multiMIL_benchmark/data/multimil/pbmc_covid_3cond/02e6ed8218'
)

CONDITION_KEY  = 'Status_on_day_collection_summary'
SAMPLE_KEY     = 'patient_id'
CELL_TYPE_KEY  = 'full_clustering'
MIN_CELLS      = 200

parser = argparse.ArgumentParser()
parser.add_argument('--method', required=True,
                    choices=['meld', 'daseq', 'milo', 'multimil', 'detect'])
parser.add_argument('--pairwise', default=None,
                    help='For DA methods: which non-reference condition to compare vs reference. '
                         'Auto-detected if not given (runs all pairwise comparisons).')
args = parser.parse_args()

METHOD = args.method
BASE_OUTDIR = 'data/ct_trial_multicond'
os.makedirs(BASE_OUTDIR, exist_ok=True)

print(f'Loading pbmc_wilk 3-cond adata...', flush=True)
adata = sc.read_h5ad(ADATA_PATH)
print(f'  {adata.n_obs} cells', flush=True)
print(f'  obs columns: {list(adata.obs.columns)[:10]}...', flush=True)

if CONDITION_KEY not in adata.obs.columns:
    raise ValueError(
        f"'{CONDITION_KEY}' not in obs. Available: {list(adata.obs.columns)}"
    )

conditions = sorted(adata.obs[CONDITION_KEY].unique().tolist())
print(f'  Conditions ({CONDITION_KEY}): {conditions}', flush=True)
print(f'  Samples per condition:', flush=True)
for c in conditions:
    n_samp = adata.obs[adata.obs[CONDITION_KEY] == c][SAMPLE_KEY].nunique()
    n_cell = (adata.obs[CONDITION_KEY] == c).sum()
    print(f'    {c}: {n_samp} samples, {n_cell} cells', flush=True)

if METHOD == 'detect':
    print('\nDetection mode: printed conditions above. Exiting.')
    sys.exit(0)

# ── Identify reference condition (Healthy / control) ──────────────────────────
ref_keywords = ['healthy', 'control', 'ctrl', 'normal', 'hc']
ref_cond = None
for kw in ref_keywords:
    for c in conditions:
        if kw.lower() in c.lower():
            ref_cond = c
            break
    if ref_cond:
        break
if ref_cond is None:
    ref_cond = conditions[0]
    print(f'  No obvious reference condition found; using first: {ref_cond}', flush=True)
else:
    print(f'  Reference condition: {ref_cond}', flush=True)

disease_conds = [c for c in conditions if c != ref_cond]
print(f'  Disease conditions: {disease_conds}', flush=True)

if args.pairwise:
    # Match by substring
    matches = [c for c in disease_conds if args.pairwise.lower() in c.lower()]
    if not matches:
        raise ValueError(f"--pairwise '{args.pairwise}' not found in {disease_conds}")
    disease_conds = [matches[0]]
    print(f'  Running only: {disease_conds[0]} vs {ref_cond}', flush=True)


def make_comparison_name(disease_c, ref_c):
    def slug(s):
        return s.lower().replace(' ', '_').replace('-', '_')
    return f'{slug(disease_c)}_vs_{slug(ref_c)}'


def compute_gt_lfc(adata_sub, condition_key, cell_type_key, disease_c, ref_c, min_cells):
    comp = adata_sub.obs.groupby([condition_key, cell_type_key]).size().unstack(fill_value=0)
    frac = comp.div(comp.sum(axis=1), axis=0)
    gt   = np.log2(frac.loc[disease_c] + 1e-6) - np.log2(frac.loc[ref_c] + 1e-6)
    ct_counts = adata_sub.obs[cell_type_key].value_counts()
    keep = ct_counts[ct_counts >= min_cells].index
    return gt.reindex(keep).dropna()


# .X is 30-dim embedding for this adata_both file
if hasattr(adata.X, 'toarray'):
    X_full = adata.X.toarray().astype('float32')
else:
    X_full = np.array(adata.X, dtype='float32')

# ── Run pairwise comparisons ──────────────────────────────────────────────────
if METHOD == 'multimil':
    # Load 3-condition pre-trained model — use cell_attn (ensemble) + per-condition bag prob
    print('\nMultiMIL 3-condition: loading from pre-trained model', flush=True)
    from run_multimil import get_both_scores_pretrained

    # get_both_scores_pretrained expects binary condition; adapt for 3-cond:
    # Load adata_both directly and extract what we need
    import torch

    # Load cell_attn from adata_both (already loaded as `adata`)
    if 'cell_attn' not in adata.obs.columns:
        raise RuntimeError("cell_attn not in adata.obs — pre-trained model output missing")
    attn_vals = adata.obs['cell_attn'].values.astype(float)

    # Get 3-column bag probability from obsm
    pred_key = f'full_predictions_{CONDITION_KEY}'
    found_key = None
    for k in adata.obsm.keys():
        if 'full_predictions' in k:
            found_key = k
            break
    if pred_key in adata.obsm:
        found_key = pred_key

    if found_key is None:
        print(f'  WARNING: bag probability key not found in obsm. '
              f'Available: {list(adata.obsm.keys())}', flush=True)
        pred_mat = None
    else:
        pred_mat = np.array(adata.obsm[found_key])
        print(f'  {found_key}: shape={pred_mat.shape}', flush=True)
        # Map columns to conditions (sorted alphabetically = multiMIL ordering)
        for ci, cn in enumerate(conditions):
            mask_c = adata.obs[CONDITION_KEY].values == cn
            col_means = [pred_mat[mask_c, j].mean() for j in range(pred_mat.shape[1])]
            print(f'    {cn}: col_means={[f"{v:.3f}" for v in col_means]}', flush=True)

    cond_vals = adata.obs[CONDITION_KEY].values
    cell_types = adata.obs[CELL_TYPE_KEY].values

    for disease_c in disease_conds:
        comp_name = make_comparison_name(disease_c, ref_cond)
        outdir = os.path.join(BASE_OUTDIR, comp_name)
        os.makedirs(outdir, exist_ok=True)
        print(f'\n=== multiMIL: {comp_name} ===', flush=True)

        # Filter to pairwise for GT LFC computation
        pair_mask = np.isin(cond_vals, [disease_c, ref_cond])
        adata_pair = adata[pair_mask]

        gt_lfc = compute_gt_lfc(adata_pair, CONDITION_KEY, CELL_TYPE_KEY,
                                 disease_c, ref_cond, MIN_CELLS)
        print(f'  GT LFC: {len(gt_lfc)} cell types', flush=True)
        print(gt_lfc.sort_values(ascending=False).to_string())

        out = pd.DataFrame({'gt_lfc': gt_lfc})

        # Attention: multiply by cond_sign (C2=disease_c vs C1=ref_cond)
        d_cond_sorted = sorted([disease_c, ref_cond])
        cond_sign_pair = np.where(cond_vals == d_cond_sorted[-1], 1.0, -1.0)
        should_negate = (disease_c != d_cond_sorted[-1])
        attn_signed = attn_vals * cond_sign_pair
        if should_negate:
            attn_signed = -attn_signed

        attn_ct = pd.Series(
            {ct: attn_signed[pair_mask & (cell_types == ct)].mean()
             for ct in gt_lfc.index if (pair_mask & (cell_types == ct)).any()},
            name='multimil_attn'
        )
        out['multimil_attn'] = attn_ct

        # Bag probability: use column most associated with disease_c
        if pred_mat is not None:
            # Find column for disease_c
            d_mask = cond_vals == disease_c
            col_d_means = [pred_mat[d_mask, j].mean() for j in range(pred_mat.shape[1])]
            best_col = int(np.argmax(col_d_means))
            print(f'  Bag prob col for {disease_c}: {best_col} '
                  f'(means: {[f"{v:.3f}" for v in col_d_means]})', flush=True)

            # Bag-mean per sample
            sample_ids = adata.obs[SAMPLE_KEY].values
            bag_mean = np.zeros(len(adata))
            for sid in np.unique(sample_ids[pair_mask]):
                m = (sample_ids == sid) & pair_mask
                if m.sum() == 0:
                    continue
                bag_mean[m] = pred_mat[m, best_col].mean()
            bagprob_score = bag_mean - 0.5

            bp_ct = pd.Series(
                {ct: bagprob_score[pair_mask & (cell_types == ct)].mean()
                 for ct in gt_lfc.index if (pair_mask & (cell_types == ct)).any()},
                name='multimil_bagprob'
            )
            out['multimil_bagprob'] = bp_ct

        # Spearman r
        for col in ['multimil_attn', 'multimil_bagprob']:
            if col in out.columns:
                valid = out[['gt_lfc', col]].dropna()
                if len(valid) >= 3:
                    r, p = spearmanr(valid['gt_lfc'], valid[col])
                    print(f'  {col}: r={r:+.4f} (p={p:.4f}, n={len(valid)})', flush=True)

        out.index.name = 'cell_type'
        outfile = os.path.join(outdir, 'multimil.tsv')
        out.to_csv(outfile, sep='\t')
        print(f'  Saved → {outfile}', flush=True)

else:
    # DA method: run pairwise for each disease condition
    for disease_c in disease_conds:
        comp_name = make_comparison_name(disease_c, ref_cond)
        outdir = os.path.join(BASE_OUTDIR, comp_name)
        os.makedirs(outdir, exist_ok=True)
        print(f'\n=== {METHOD}: {comp_name} ===', flush=True)

        pair_mask = np.isin(adata.obs[CONDITION_KEY].values, [disease_c, ref_cond])
        adata_pair = adata[pair_mask].copy()
        X_pair     = X_full[pair_mask]
        print(f'  {adata_pair.n_obs} cells, '
              f'{adata_pair.obs[SAMPLE_KEY].nunique()} samples', flush=True)

        gt_lfc = compute_gt_lfc(adata_pair, CONDITION_KEY, CELL_TYPE_KEY,
                                 disease_c, ref_cond, MIN_CELLS)
        print(f'  GT LFC: {len(gt_lfc)} cell types', flush=True)
        print(gt_lfc.sort_values(ascending=False).to_string())

        conds_sorted = sorted(adata_pair.obs[CONDITION_KEY].unique().tolist())
        should_negate = (disease_c != conds_sorted[-1])

        if METHOD == 'meld':
            from run_meld import get_cell_scores
            raw = get_cell_scores(adata_pair, X_pair, CONDITION_KEY, SAMPLE_KEY,
                                  {'knn': 30, 'beta': 67, 'n_jobs': 8})
        elif METHOD == 'daseq':
            from run_daseq import get_cell_scores
            raw = get_cell_scores(adata_pair, X_pair, CONDITION_KEY, SAMPLE_KEY,
                                  {'k_list': [10, 20, 30, 40, 50], 'n_jobs': 8})
        elif METHOD == 'milo':
            from run_milo import get_cell_scores
            raw = get_cell_scores(adata_pair, X_pair, CONDITION_KEY, SAMPLE_KEY,
                                  {'k': 30, 'prop': 0.1, 'n_jobs': 8})

        scores = -np.array(raw, dtype=float) if should_negate else np.array(raw, dtype=float)
        cell_types_pair = adata_pair.obs[CELL_TYPE_KEY].values

        ct_scores = pd.Series(
            {ct: scores[cell_types_pair == ct].mean()
             for ct in gt_lfc.index if (cell_types_pair == ct).any()},
            name=METHOD
        )
        out = pd.DataFrame({'gt_lfc': gt_lfc, METHOD: ct_scores})
        valid = out.dropna()
        if len(valid) >= 3:
            r, p = spearmanr(valid['gt_lfc'], valid[METHOD])
            print(f'\n  Spearman r={r:+.4f} (p={p:.4f}, n={len(valid)})', flush=True)
        print(ct_scores.sort_values(ascending=False).to_string())

        out.index.name = 'cell_type'
        outfile = os.path.join(outdir, f'{METHOD}.tsv')
        out.to_csv(outfile, sep='\t')
        print(f'  Saved → {outfile}', flush=True)

print('\nDone.', flush=True)
