"""
Multi-condition bag-probability scoring — fills the gap left by multicond_trial.py.

multicond_trial.py's multiMIL branch reads the 3-column bag prediction matrix from
adata.obsm['full_predictions_*']. That key is NOT present in
02e6ed8218_adata_both.h5ad, so the bagprob branch silently skipped and
data/ct_trial_multicond/*/multimil.tsv contains only `multimil_attn`
(= per-cell attention x condition sign).

This script regenerates the predictions by running inference with the saved
split-0 checkpoint (same procedure as run_multimil.get_both_scores_pretrained),
then computes, for each pairwise comparison against Healthy:

  multimil_bagprob  — P(disease | bag) - 0.5, bag-mean, averaged per cell type
  multimil_attn     — attention x condition sign (recomputed, sanity check vs existing)
  uniform_x_sign    — CONSTANT attention x condition sign; the null for the attn metric

Usage:
    python scripts/multicond_bagprob.py [--device cpu|cuda]

Output: data/ct_trial_multicond/{comparison}/multimil_bagprob.tsv
        (existing multimil.tsv files are left untouched)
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

BENCHMARK_DIR = '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark'
os.chdir(BENCHMARK_DIR)
sys.path.insert(0, os.path.join(BENCHMARK_DIR, 'scripts'))

ADATA_PATH = (
    '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
    '/multiMIL_benchmark/data/multimil/pbmc_covid_3cond'
    '/02e6ed8218_adata_both.h5ad'
)
MODEL_DIR = (
    '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
    '/multiMIL_benchmark/data/multimil/pbmc_covid_3cond/02e6ed8218'
)

CONDITION_KEY = 'Status_on_day_collection_summary'
SAMPLE_KEY    = 'patient_id'
CELL_TYPE_KEY = 'full_clustering'
REF_COND      = 'Healthy'
MIN_CELLS     = 200
BASE_OUTDIR   = 'data/ct_trial_multicond'
PRED_CACHE    = 'data/ct_trial_multicond/full_predictions_3cond.npz'

parser = argparse.ArgumentParser()
parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
parser.add_argument('--batch_size', type=int, default=256)
args = parser.parse_args()


def compute_gt_lfc(obs, disease_c, ref_cond):
    """log2 (disease fraction / reference fraction) per cell type."""
    m = obs[CONDITION_KEY].isin([disease_c, ref_cond])
    sub = obs[m]
    d = sub[sub[CONDITION_KEY] == disease_c][CELL_TYPE_KEY].value_counts()
    r = sub[sub[CONDITION_KEY] == ref_cond][CELL_TYPE_KEY].value_counts()
    cts = [c for c in sub[CELL_TYPE_KEY].unique()
           if (sub[CELL_TYPE_KEY] == c).sum() >= MIN_CELLS
           and d.get(c, 0) > 0 and r.get(c, 0) > 0]
    return pd.Series(
        {c: np.log2((d[c] / d.sum()) / (r[c] / r.sum())) for c in cts}
    ).sort_values(ascending=False)


print('Loading adata_both...', flush=True)
adata = sc.read_h5ad(ADATA_PATH)
print(f'  {adata.n_obs} cells, conditions: '
      f'{adata.obs[CONDITION_KEY].value_counts().to_dict()}', flush=True)

conditions_sorted = sorted(adata.obs[CONDITION_KEY].unique().tolist())
disease_conds = [c for c in conditions_sorted if c != REF_COND]
print(f'  reference={REF_COND}, disease={disease_conds}', flush=True)

# ── 1. bag predictions: reuse cache, else run split-0 checkpoint inference ────
if os.path.exists(PRED_CACHE):
    print(f'Loading cached predictions from {PRED_CACHE}', flush=True)
    z = np.load(PRED_CACHE, allow_pickle=True)
    pred_mat = z['pred']
    pred_names = z['obs_names']
    pred_df = pd.DataFrame(pred_mat, index=pred_names)
else:
    print('Running split-0 checkpoint inference (no cache found)...', flush=True)
    from multimil.model import MILClassifier
    import torch

    split_col = 'split0'
    train_ad = adata[adata.obs[split_col] == 'train'].copy()
    val_ad   = adata[adata.obs[split_col] != 'train'].copy()
    train_ad = train_ad[train_ad.obs[SAMPLE_KEY].sort_values().index].copy()
    val_ad   = val_ad[val_ad.obs[SAMPLE_KEY].sort_values().index].copy()
    print(f'  train={train_ad.n_obs} cells, val={val_ad.n_obs} cells', flush=True)

    MILClassifier.setup_anndata(
        train_ad, categorical_covariate_keys=[SAMPLE_KEY, CONDITION_KEY])
    mil = MILClassifier(train_ad, sample_key=SAMPLE_KEY,
                        classification=[CONDITION_KEY], scoring='gated_attn')

    ckpt_dir = os.path.join(MODEL_DIR, '0', 'checkpoints')
    ckpt = sorted(f for f in os.listdir(ckpt_dir) if f.endswith('.ckpt'))[0]
    print(f'  checkpoint: {ckpt}', flush=True)
    sd = torch.load(os.path.join(ckpt_dir, ckpt), map_location='cpu')['state_dict']
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    mil.module.load_state_dict(sd, strict=False)
    mil.is_trained_ = True

    mil.get_model_output(train_ad, batch_size=args.batch_size)
    query = MILClassifier.load_query_data(val_ad, reference_model=mil)
    query.is_trained_ = True
    query.get_model_output(val_ad, batch_size=args.batch_size)

    pred_key = f'full_predictions_{CONDITION_KEY}'
    frames = []
    for split_ad, label in [(train_ad, 'train'), (val_ad, 'val')]:
        if pred_key not in split_ad.obsm:
            raise RuntimeError(
                f'{label}: {pred_key} missing; obsm={list(split_ad.obsm.keys())}')
        mat = np.asarray(split_ad.obsm[pred_key])
        print(f'  {label}: predictions shape={mat.shape}', flush=True)
        frames.append(pd.DataFrame(mat, index=split_ad.obs_names))
    pred_df = pd.concat(frames)
    os.makedirs(os.path.dirname(PRED_CACHE), exist_ok=True)
    np.savez_compressed(PRED_CACHE, pred=pred_df.values,
                        obs_names=pred_df.index.to_numpy().astype(str))
    print(f'  cached → {PRED_CACHE}', flush=True)

pred_df = pred_df.reindex(adata.obs_names)
pred_mat = pred_df.values.astype(float)
print(f'  prediction matrix: {pred_mat.shape}, '
      f'{np.isnan(pred_mat[:, 0]).sum()} cells unmatched', flush=True)

# Report which column tracks which condition
for cn in conditions_sorted:
    m = adata.obs[CONDITION_KEY].values == cn
    print(f'    {cn}: col means = '
          f'{[f"{pred_mat[m, j].mean():.3f}" for j in range(pred_mat.shape[1])]}',
          flush=True)

# ── 2. per-comparison cell-type scoring ──────────────────────────────────────
attn_vals  = adata.obs['cell_attn'].values.astype(float)
cond_vals  = adata.obs[CONDITION_KEY].values
cell_types = adata.obs[CELL_TYPE_KEY].values
sample_ids = adata.obs[SAMPLE_KEY].values

summary = []
for disease_c in disease_conds:
    comp = f'{disease_c.lower()}_vs_{REF_COND.lower()}'
    outdir = os.path.join(BASE_OUTDIR, comp)
    os.makedirs(outdir, exist_ok=True)
    print(f'\n=== {comp} ===', flush=True)

    pair_mask = np.isin(cond_vals, [disease_c, REF_COND])
    gt_lfc = compute_gt_lfc(adata.obs, disease_c, REF_COND)
    print(f'  {len(gt_lfc)} cell types pass min_cells={MIN_CELLS}', flush=True)

    # attention x sign (as currently reported)
    d_sorted = sorted([disease_c, REF_COND])
    sign = np.where(cond_vals == d_sorted[-1], 1.0, -1.0)
    if disease_c != d_sorted[-1]:
        sign = -sign
    attn_signed = attn_vals * sign

    # bag probability for this disease condition
    d_mask = cond_vals == disease_c
    best_col = int(np.argmax([pred_mat[d_mask, j].mean()
                              for j in range(pred_mat.shape[1])]))
    print(f'  bagprob column for {disease_c}: {best_col}', flush=True)
    bag_mean = np.full(len(adata), np.nan)
    for sid in np.unique(sample_ids[pair_mask]):
        m = (sample_ids == sid) & pair_mask
        if m.sum():
            bag_mean[m] = np.nanmean(pred_mat[m, best_col])
    bagprob = bag_mean - 0.5

    rows = {}
    for ct in gt_lfc.index:
        k = pair_mask & (cell_types == ct)
        if not k.any():
            continue
        rows[ct] = dict(
            gt_lfc=gt_lfc[ct],
            multimil_bagprob=np.nanmean(bagprob[k]),
            multimil_attn=attn_signed[k].mean(),
            uniform_x_sign=sign[k].mean(),
        )
    out = pd.DataFrame(rows).T
    out.index.name = 'cell_type'

    print(f'  {"score":<20s} {"spearman r":>10s}', flush=True)
    for col in ['multimil_bagprob', 'multimil_attn', 'uniform_x_sign']:
        v = out[['gt_lfc', col]].dropna()
        r, p = spearmanr(v['gt_lfc'], v[col])
        print(f'  {col:<20s} {r:>+10.4f}  (p={p:.2g}, n={len(v)})', flush=True)
        summary.append(dict(comparison=comp, score=col, spearman_r=round(r, 4),
                            pval=p, n_cell_types=len(v)))

    f = os.path.join(outdir, 'multimil_bagprob.tsv')
    out.to_csv(f, sep='\t')
    print(f'  saved → {f}', flush=True)

sdf = pd.DataFrame(summary)
sf = os.path.join(BASE_OUTDIR, 'bagprob_summary.tsv')
sdf.to_csv(sf, sep='\t', index=False)
print(f'\n=== summary → {sf} ===', flush=True)
print(sdf.to_string(index=False), flush=True)
