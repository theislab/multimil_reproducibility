"""
Macrophage profibrotic AUROC — HLCA IPF dataset.

For HLCA macrophages (158k cells): does each method's per-cell score predict
SPP1-high (profibrotic) cells better than the others?

Design mirrors the COVID IFN1 analysis (substate_analysis.py) exactly:
  - Ground truth: SPP1 expression from full HLCA (column 53987 in gene_symbol order)
  - Methods: MELD, DA-seq, multiMIL (cell_attn from pre-trained model)
  - Metric: AUROC(score, SPP1 > median within macrophages) + top-10% delta

Uses:
  - adata_both  : pre-trained model output, cell_attn + embedding reference for obs_names
  - embed file  : 30-dim embedding for running MELD/DA-seq
  - full HLCA   : gene expression, SPP1 extraction

Output: data/macrophage_profibrotic/results.tsv
"""
import os, sys, h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import anndata as ad
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
BENCH = '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark'
os.chdir(BENCH)

ADATA_BOTH  = ('/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
               '/multiMIL_benchmark/data/multimil/hlca_healthy_ipf'
               '/52db3ba748_adata_both.h5ad')
EMBED_FILE  = ('/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya'
               '/multimil_reproducibility/pipeline_mil/data/pp'
               '/hlca_healthy_ipf_embed_balanced_final.h5ad')
FULL_HLCA   = ('/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya'
               '/multimil_reproducibility/pipeline_mil/data/raw'
               '/HLCA_full_v1.1_to_share.h5ad')

OUTDIR = 'data/macrophage_profibrotic'
os.makedirs(OUTDIR, exist_ok=True)

CONDITION_KEY = 'lung_condition_coarse'
SAMPLE_KEY    = 'sample'
DISEASE_COND  = 'IPF'
CELL_TYPE     = 'Macrophages'
CT_KEY        = 'ann_level_3_label_final'

# ── Step 1: load macrophage cells from adata_both ─────────────────────────────
print('Loading adata_both (macrophages)...', flush=True)
adata_b = sc.read_h5ad(ADATA_BOTH)
mac_mask = adata_b.obs[CT_KEY] == CELL_TYPE
adata_mac = adata_b[mac_mask].copy()
del adata_b
print(f'  {adata_mac.n_obs} macrophages  '
      f'IPF={( adata_mac.obs[CONDITION_KEY]=="IPF").sum()}  '
      f'Healthy={(adata_mac.obs[CONDITION_KEY]=="Healthy").sum()}', flush=True)

mac_names = adata_mac.obs_names.tolist()
cell_attn  = adata_mac.obs['cell_attn'].values.astype(float)
cond_vals  = adata_mac.obs[CONDITION_KEY].values
cond_sign  = np.where(cond_vals == DISEASE_COND, 1.0, -1.0)
samples    = adata_mac.obs[SAMPLE_KEY].values

# ── Step 2: extract SPP1 expression from full HLCA for these cells ────────────
print('Extracting SPP1 from full HLCA...', flush=True)
SPP1_COL = 53987   # verified index of SPP1 in gene_symbol order

with h5py.File(FULL_HLCA, 'r') as f:
    full_names = f['obs/_index'][:].astype(str)
    name_to_idx = {n: i for i, n in enumerate(full_names)}
    mac_row_idx = np.array([name_to_idx[n] for n in mac_names], dtype=np.int64)
    # Sort for sequential disk access, then unsort
    sort_order = np.argsort(mac_row_idx)
    unsort_order = np.argsort(sort_order)
    sorted_idx = mac_row_idx[sort_order]

    indptr = f['X/indptr'][:]
    spp1_vals = np.zeros(len(sorted_idx), dtype=np.float32)
    for k, row in enumerate(sorted_idx):
        start, end = int(indptr[row]), int(indptr[row + 1])
        if end > start:
            cols = f['X/indices'][start:end]
            hit  = np.where(cols == SPP1_COL)[0]
            if len(hit):
                spp1_vals[k] = f['X/data'][start + hit[0]]

spp1 = spp1_vals[unsort_order]
print(f'  SPP1: min={spp1.min():.2f} max={spp1.max():.2f} '
      f'non-zero={( spp1>0).sum()} ({100*(spp1>0).mean():.1f}%)', flush=True)

# Also build a profibrotic composite (mean of top markers, log-normalised)
MARKERS = {'SPP1': 53987, 'TREM2': 56483, 'GPNMB': 28646, 'LGMN': 32658}
print(f'Extracting {len(MARKERS)} profibrotic markers...', flush=True)
marker_mat = np.zeros((len(mac_names), len(MARKERS)), dtype=np.float32)
with h5py.File(FULL_HLCA, 'r') as f:
    indptr = f['X/indptr'][:]
    for mi, (gene, col) in enumerate(MARKERS.items()):
        for k, row in enumerate(sorted_idx):
            start, end = int(indptr[row]), int(indptr[row + 1])
            if end > start:
                cols = f['X/indices'][start:end]
                hit  = np.where(cols == col)[0]
                if len(hit):
                    marker_mat[sort_order[k], mi] = f['X/data'][start + hit[0]]
# log-normalise each marker then average
lognorm = np.log1p(marker_mat)
profib_score = lognorm.mean(axis=1)
print(f'  Profibrotic composite: mean={profib_score.mean():.3f} std={profib_score.std():.3f}', flush=True)

# ── Step 3: load 30-dim embedding for MELD / DA-seq ──────────────────────────
print('Loading 30-dim embedding...', flush=True)
embed_full = sc.read_h5ad(EMBED_FILE, backed='r')
common = [n for n in mac_names if n in embed_full.obs_names]
print(f'  {len(common)}/{len(mac_names)} macrophages found in embed file', flush=True)
common_set = set(common)
common_mask = np.array([n in common_set for n in mac_names])

embed_mac = embed_full[common].to_memory()
embed_full.file.close()
X_embed = np.array(embed_mac.X.toarray() if hasattr(embed_mac.X, 'toarray') else embed_mac.X,
                   dtype='float32')
del embed_mac

# Align SPP1/profib to the common subset
spp1_common    = spp1[common_mask]
profib_common  = profib_score[common_mask]
cond_common    = cond_vals[common_mask]
samples_common = samples[common_mask]
cond_sign_c    = cond_sign[common_mask]
attn_common    = cell_attn[common_mask]

# Build adata for DA methods
adata_da = ad.AnnData(
    X=sp.csr_matrix(X_embed),
    obs=pd.DataFrame({
        CONDITION_KEY: cond_common,
        SAMPLE_KEY:    samples_common,
    }, index=common),
)

# ── Step 4: run MELD and DA-seq ───────────────────────────────────────────────
from run_meld  import get_cell_scores as meld_scores
from run_daseq import get_cell_scores as daseq_scores

conditions_sorted = sorted(np.unique(cond_common).tolist())
should_negate = (DISEASE_COND != conditions_sorted[-1])

print('Running MELD...', flush=True)
meld_s = np.array(meld_scores(adata_da, X_embed, CONDITION_KEY, SAMPLE_KEY,
                               {'knn': 30, 'beta': 67, 'n_jobs': 8}), dtype=float)
if should_negate: meld_s = -meld_s

print('Running DA-seq...', flush=True)
daseq_s = np.array(daseq_scores(adata_da, X_embed, CONDITION_KEY, SAMPLE_KEY,
                                 {'k_list': [10, 20, 30, 40, 50], 'n_jobs': 8}), dtype=float)
if should_negate: daseq_s = -daseq_s

# multiMIL: attn × cond_sign (pre-trained, no retraining needed)
multimil_s = attn_common * cond_sign_c

# ── Step 5: compute AUROCs and top-10% deltas ─────────────────────────────────
def analyse(name, score, ground_truth):
    med = np.median(ground_truth)
    p75 = np.percentile(ground_truth, 75)
    label_med = (ground_truth > med).astype(int)
    label_p75 = (ground_truth > p75).astype(int)
    auroc_med = roc_auc_score(label_med, score)
    auroc_p75 = roc_auc_score(label_p75, score)
    top10 = score >= np.percentile(score, 90)
    delta   = ground_truth[top10].mean() - ground_truth[~top10].mean()
    r, pval = spearmanr(score, ground_truth)
    print(f'  {name:20s}  AUROC(>med)={auroc_med:.3f}  AUROC(>p75)={auroc_p75:.3f}  '
          f'top10_delta={delta:+.4f}  Spearman_r={r:+.3f}')
    return dict(method=name, auroc_gt_median=auroc_med, auroc_gt_p75=auroc_p75,
                top10_delta=delta, spearman_r=r, pval=pval,
                gt='SPP1' if 'SPP1' in name else 'profibrotic')

records = []
print('\n=== Ground truth: SPP1 expression ===')
for name, score in [('MELD', meld_s), ('DA-seq', daseq_s), ('MultiMIL_attn', multimil_s)]:
    records.append(analyse(name + '_SPP1', score, spp1_common))

print('\n=== Ground truth: profibrotic composite (SPP1+TREM2+GPNMB+LGMN) ===')
for name, score in [('MELD', meld_s), ('DA-seq', daseq_s), ('MultiMIL_attn', multimil_s)]:
    records.append(analyse(name + '_profib', score, profib_common))

out = pd.DataFrame(records)
out.to_csv(f'{OUTDIR}/results.tsv', sep='\t', index=False)
print(f'\nSaved → {OUTDIR}/results.tsv')
