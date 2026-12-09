"""
Experiment A: Within-cell-type resolution benchmark.

Question: within a DA cell type, can each method identify which specific
sub-population is most disease-associated?

For each target DA cell type:
  1. Extract cells of that type from the dataset embedding
  2. Leiden cluster at fine resolution → subclusters
  3. Per subcluster: compute disease fraction (ground truth)
  4. Get per-cell method scores:
       MELD/DAseq/Milo — run on extracted cells with disease/ref labels
       multiMIL        — attention from model trained on full dataset
  5. Spearman r(disease fraction, mean score per subcluster)

Usage:
    python scripts/within_type_benchmark.py --method meld --dataset hlca --leiden_seed 42
    python scripts/within_type_benchmark.py --method multimil --dataset covid_pbmc --leiden_seed 0

Output:
    data/within_type/{method}_{dataset}_s{leiden_seed}_within_r.tsv
    data/within_type/{method}_{dataset}_s{leiden_seed}_subclusters.tsv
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

BENCHMARK_DIR = '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark'
os.chdir(BENCHMARK_DIR)

DATASET_CONFIGS = {
    'hlca': {
        'data_path': (
            '/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya'
            '/multimil_reproducibility/pipeline_mil/data/pp'
            '/hlca_healthy_ipf_embed_balanced_final.h5ad'
        ),
        'use_rep': None,  # .X is already the 30-dim embedding
        'condition_key': 'lung_condition_coarse',
        'sample_key': 'sample',
        'cell_type_key': 'ann_level_3_label_final',
        'disease_cond': 'IPF',
        'target_types': [
            'Macrophages', 'Fibroblasts', 'Myofibroblasts',
            'Monocytes', 'Dendritic cells', 'AT2', 'AT1',
        ],
        'min_cells': 200,
        'min_subcluster_cells': 50,
        # Pre-trained model — avoids re-training on 450k cells
        'pretrained_adata_path': (
            '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL'
            '/multiMIL_benchmark/data/multimil/hlca_healthy_ipf'
            '/52db3ba748_adata_both.h5ad'
        ),
    },
    'covid_pbmc': {
        'data_path': 'data/real/covid_pbmc.h5ad',
        'use_rep': 'X_pca',
        'condition_key': 'Status',
        'sample_key': 'sample',
        'cell_type_key': 'cell_type',
        'disease_cond': 'COVID',
        'target_types': [
            'CD14 Monocyte', 'NK', 'CD4 T', 'B', 'CD16 Monocyte', 'CD8 T',
        ],
        'min_cells': 100,
        'min_subcluster_cells': 30,
        # drop_x: True releases the large count matrix (.X) after embedding extraction
        # so that sklearn fork-based parallelism (n_jobs>1) doesn't copy it 8×.
        'drop_x': True,
        # No pre-trained model — train fresh on full dataset once
    },
}

parser = argparse.ArgumentParser()
parser.add_argument('--method', required=True,
                    choices=['meld', 'daseq', 'milo', 'multimil'])
parser.add_argument('--dataset', default='hlca',
                    choices=list(DATASET_CONFIGS.keys()))
parser.add_argument('--leiden_resolution', type=float, default=1.0)
parser.add_argument('--leiden_seed', type=int, default=42,
                    help='Random state for Leiden clustering (vary to estimate variance).')
parser.add_argument('--min_subcluster_cells', type=int, default=None,
                    help='Override minimum cells per subcluster.')
args = parser.parse_args()

METHOD  = args.method
DATASET = args.dataset
cfg     = DATASET_CONFIGS[DATASET]

CONDITION_KEY  = cfg['condition_key']
SAMPLE_KEY     = cfg['sample_key']
CELL_TYPE_KEY  = cfg['cell_type_key']
DISEASE_COND   = cfg['disease_cond']
TARGET_TYPES   = cfg['target_types']
MIN_CELLS      = cfg['min_cells']
MIN_SUB        = args.min_subcluster_cells if args.min_subcluster_cells else cfg['min_subcluster_cells']

OUTDIR = 'data/within_type'
os.makedirs(OUTDIR, exist_ok=True)

print(f'=== Within-type benchmark: {METHOD} | {DATASET} | leiden_seed={args.leiden_seed} ===',
      flush=True)
print(f'Loading {cfg["data_path"]}...', flush=True)
adata_full = sc.read_h5ad(cfg['data_path'])
print(f'  {adata_full.n_obs} cells, conditions: '
      f'{adata_full.obs[CONDITION_KEY].value_counts().to_dict()}', flush=True)

# Extract embedding
use_rep = cfg.get('use_rep')
if use_rep is None:
    # .X is already the embedding
    if hasattr(adata_full.X, 'toarray'):
        X_full = adata_full.X.toarray().astype('float32')
    else:
        X_full = np.array(adata_full.X, dtype='float32')
else:
    X_full = np.array(adata_full.obsm[use_rep], dtype='float32')

# Free the count matrix if present (avoids 8× memory duplication from n_jobs forking)
if cfg.get('drop_x') and use_rep is not None:
    import scipy.sparse as sp_mem
    adata_full.X = sp_mem.csr_matrix((adata_full.n_obs, adata_full.n_vars), dtype='float32')
    print('  Released .X count matrix to reduce memory footprint.', flush=True)

conditions_sorted = sorted(adata_full.obs[CONDITION_KEY].unique().tolist())
should_negate = (DISEASE_COND != conditions_sorted[-1])
print(f'  Conditions sorted: {conditions_sorted}, disease={DISEASE_COND}, '
      f'negate={should_negate}', flush=True)

# ── Load / train multiMIL attention on FULL dataset (once, before cell-type loop) ──
attn_series = None
if METHOD == 'multimil':
    pretrained_path = cfg.get('pretrained_adata_path')
    if pretrained_path:
        print(f'Loading pre-trained multiMIL attention from {pretrained_path}...', flush=True)
        adata_both = sc.read_h5ad(pretrained_path)
        if 'cell_attn' not in adata_both.obs.columns:
            raise RuntimeError("cell_attn not found in adata_both.obs")
        attn_series = adata_both.obs['cell_attn'].astype(float)
        print(f'  cell_attn range: [{attn_series.min():.5f}, {attn_series.max():.5f}]', flush=True)
    else:
        print(f'Training fresh multiMIL on full {DATASET} dataset...', flush=True)
        from run_multimil import get_cell_scores as mm_get_cell_scores
        raw_attn = mm_get_cell_scores(
            adata_full, X_full, CONDITION_KEY, SAMPLE_KEY,
            {'max_epochs': 200, 'learning_rate': 1e-4, 'batch_size': 256},
        )
        # raw_attn already has cond_sign baked in; store as Series indexed by cell barcode
        # so we can use the same reindex logic as the pre-trained case
        # We need the unsigned attention for the per-cell-type loop where we re-apply cond_sign
        # Re-extract: get_cell_scores returns attn * cond_sign; we need attn only
        # → train model explicitly here to get raw attn before signing
        import scipy.sparse as sp
        import anndata as ad
        try:
            from multimil.model import MILClassifier
        except ImportError:
            raise ImportError("Install multiMIL: pip install multimil")
        adata_tmp = ad.AnnData(
            X=sp.csr_matrix(X_full.astype('float32')),
            obs=adata_full.obs[[SAMPLE_KEY, CONDITION_KEY]].copy(),
        )
        MILClassifier.setup_anndata(
            adata_tmp, categorical_covariate_keys=[SAMPLE_KEY, CONDITION_KEY])
        model = MILClassifier(
            adata_tmp, sample_key=SAMPLE_KEY,
            classification=[CONDITION_KEY], scoring='gated_attn')
        model.train(
            max_epochs=200, lr=1e-4, batch_size=256,
            train_size=0.9, early_stopping=True,
            early_stopping_monitor='train_loss')
        model.get_model_output(adata_tmp)
        if 'cell_attn' not in adata_tmp.obs.columns:
            raise RuntimeError("cell_attn not in obs after training")
        attn_series = adata_tmp.obs['cell_attn'].copy()
        attn_series.index = adata_full.obs_names
        print(f'  cell_attn range: [{attn_series.min():.5f}, {attn_series.max():.5f}]', flush=True)

# ── Per-cell-type loop ────────────────────────────────────────────────────────
all_rows      = []
subclust_rows = []

for ct in TARGET_TYPES:
    ct_mask = adata_full.obs[CELL_TYPE_KEY] == ct
    n = int(ct_mask.sum())
    if n < MIN_CELLS:
        print(f'\n  Skipping {ct}: only {n} cells (< {MIN_CELLS})', flush=True)
        continue
    print(f'\n=== {ct} (n={n}) ===', flush=True)

    adata_ct = adata_full[ct_mask].copy()
    X_ct = X_full[ct_mask]

    # Subcluster within cell type
    adata_ct.obsm['X_emb'] = X_ct
    sc.pp.neighbors(adata_ct, use_rep='X_emb', n_neighbors=15, n_pcs=None)
    sc.tl.leiden(adata_ct, resolution=args.leiden_resolution,
                 key_added='sub_leiden', random_state=args.leiden_seed)
    n_sub = adata_ct.obs['sub_leiden'].nunique()
    print(f'  Leiden r={args.leiden_resolution} seed={args.leiden_seed}: '
          f'{n_sub} subclusters', flush=True)

    sub_disease = adata_ct.obs.groupby('sub_leiden')[CONDITION_KEY].apply(
        lambda g: (g == DISEASE_COND).mean()
    )
    sub_sizes = adata_ct.obs['sub_leiden'].value_counts()
    valid = sub_sizes[sub_sizes >= MIN_SUB].index
    sub_disease = sub_disease.reindex(valid).dropna()

    disease_overall = (adata_ct.obs[CONDITION_KEY] == DISEASE_COND).mean()
    print(f'  Overall disease fraction: {disease_overall:.3f}  '
          f'subcluster range [{sub_disease.min():.3f}, {sub_disease.max():.3f}]  '
          f'({len(sub_disease)} valid subclusters)', flush=True)

    if len(sub_disease) < 3:
        print(f'  Too few valid subclusters — skipping', flush=True)
        continue

    # Per-cell method scores → dict of metric_name: array
    if METHOD == 'meld':
        from run_meld import get_cell_scores
        raw = get_cell_scores(adata_ct, X_ct, CONDITION_KEY, SAMPLE_KEY,
                              {'knn': 30, 'beta': 67, 'n_jobs': 8})
        scored = {'score': -np.array(raw, dtype=float) if should_negate
                           else np.array(raw, dtype=float)}

    elif METHOD == 'daseq':
        from run_daseq import get_cell_scores
        raw = get_cell_scores(adata_ct, X_ct, CONDITION_KEY, SAMPLE_KEY,
                              {'k_list': [10, 20, 30, 40, 50], 'n_jobs': 8})
        scored = {'score': -np.array(raw, dtype=float) if should_negate
                           else np.array(raw, dtype=float)}

    elif METHOD == 'milo':
        from run_milo import get_cell_scores
        raw = get_cell_scores(adata_ct, X_ct, CONDITION_KEY, SAMPLE_KEY,
                              {'k': 30, 'prop': 0.1, 'n_jobs': 8})
        scored = {'score': -np.array(raw, dtype=float) if should_negate
                           else np.array(raw, dtype=float)}

    elif METHOD == 'multimil':
        attn_vals = attn_series.reindex(adata_ct.obs_names).values.astype(float)
        scored = {}

        # Signed attention: attn × cond_sign, negated when disease is not alphabetically last.
        # Positive = disease-enriched (consistent with other methods).
        cond_vals = adata_ct.obs[CONDITION_KEY].values
        cond_sign = np.where(cond_vals == conditions_sorted[-1], 1.0, -1.0)
        raw_signed = attn_vals * cond_sign
        scored['attn_signed'] = -raw_signed if should_negate else raw_signed

        # High-attention fraction per subcluster (primary metrics).
        # Threshold = within this cell type so every cell type has a comparable baseline.
        # Per subcluster: mean of 0/1 = fraction of high-attention cells.
        for top_k, label in [(0.01, 'top01'), (0.05, 'top05'), (0.10, 'top10'),
                             (0.20, 'top20'), (0.30, 'top30')]:
            threshold = np.quantile(attn_vals, 1.0 - top_k)
            scored[f'attn_{label}'] = (attn_vals >= threshold).astype(float)
            print(f'    attn_{label}: threshold={threshold:.5f}  '
                  f'n_high={int((attn_vals >= threshold).sum())}', flush=True)

    # Per-subcluster mean score → Spearman r, one row per metric
    for metric_name, score_arr in scored.items():
        adata_ct.obs['_score'] = score_arr
        sub_score = adata_ct.obs.groupby('sub_leiden')['_score'].mean().reindex(valid)
        common = sub_disease.index.intersection(sub_score.dropna().index)

        if len(common) < 3:
            continue

        r, pval = spearmanr(sub_disease[common].values, sub_score[common].values)
        print(f'  [{metric_name}] Spearman r={r:+.4f}  p={pval:.4f}  '
              f'n_sub={len(common)}', flush=True)

        all_rows.append({
            'dataset': DATASET, 'cell_type': ct, 'method': METHOD,
            'metric': metric_name,
            'leiden_seed': args.leiden_seed, 'leiden_resolution': args.leiden_resolution,
            'spearman_r': r, 'pval': pval,
            'n_subclusters': len(common), 'n_cells': n,
            'disease_frac_range': f'{sub_disease.min():.3f}–{sub_disease.max():.3f}',
        })
        for sub in common:
            subclust_rows.append({
                'dataset': DATASET, 'cell_type': ct, 'method': METHOD,
                'metric': metric_name,
                'leiden_seed': args.leiden_seed, 'subcluster': sub,
                'disease_fraction': float(sub_disease[sub]),
                'method_score': float(sub_score[sub]),
                'n_cells': int(sub_sizes.get(sub, 0)),
            })

# ── Save ──────────────────────────────────────────────────────────────────────
df_r   = pd.DataFrame(all_rows)
df_sub = pd.DataFrame(subclust_rows)

tag = f'{METHOD}_{DATASET}_s{args.leiden_seed}_lr{args.leiden_resolution}'
r_path   = os.path.join(OUTDIR, f'{tag}_within_r.tsv')
sub_path = os.path.join(OUTDIR, f'{tag}_subclusters.tsv')
df_r.to_csv(r_path,   sep='\t', index=False)
df_sub.to_csv(sub_path, sep='\t', index=False)

print(f'\nSaved: {r_path}')
print(f'Saved: {sub_path}')
print('\n=== Summary ===')
if not df_r.empty:
    print(df_r[['cell_type', 'spearman_r', 'pval', 'n_subclusters']].to_string(index=False))
else:
    print('No results (all cell types skipped).')
