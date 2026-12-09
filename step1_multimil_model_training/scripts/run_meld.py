"""
MELD differential abundance method adapted for sample-level condition classification.

MELD (Manifold Enhancement of Latent Dimensions) estimates the likelihood of each cell
belonging to each biological sample, using graph signal processing on the data manifold.

Strategy per CV split:
1. Build a data graph on ALL cells (train + val).
2. Run MELD using only TRAIN sample labels (val cells contribute to graph topology
   but not to the density estimation, mirroring the supervised split).
3. Aggregate per-condition likelihoods across each val sample's cells.
4. Predict val sample condition = argmax of mean condition likelihood.

Requires: meld, graphtools
  pip install meld graphtools
"""

import scanpy as sc
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')


def run_meld(adata, sample_key, condition_key, n_splits, params, method, label_key, **kwargs):
    try:
        import meld
        import graphtools as gt
    except ImportError:
        raise ImportError(
            "meld and graphtools are required. Install with: pip install meld graphtools"
        )

    use_rep = params.get('use_rep', 'X_pca')
    n_pcs = int(params.get('n_pcs', 30))
    knn = int(params.get('knn', 30))
    beta = int(params.get('beta', 67))       # MELD smoothing parameter
    n_jobs = int(params.get('n_jobs', 1))
    max_cells = int(params.get('max_cells', 50000))  # subsample cap for large datasets

    # If the requested representation is not in obsm, copy .X into it.
    if use_rep not in adata.obsm:
        import scipy.sparse as sp
        X_raw = adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X)
        adata.obsm[use_rep] = X_raw
        print(f"Note: '{use_rep}' not in obsm — copied .X (shape {X_raw.shape})")

    conditions = sorted(np.unique(adata.obs[condition_key]).tolist())

    dfs = []

    for i in range(n_splits):
        print(f'Processing split = {i}...')

        train_mask = adata.obs[f'split{i}'] == 'train'
        val_mask = adata.obs[f'split{i}'] == 'val'

        # ----- Step 1: build graph — subsample if dataset is very large -----
        n_total = len(adata)
        rng = np.random.default_rng(seed=i)
        if n_total > max_cells:
            # Reserve at least half of max_cells for train so MELD has multi-sample labels.
            # Cap val at max_cells // 2 and fill the rest with train cells.
            n_val_total = int(val_mask.sum())
            n_val_keep = min(n_val_total, max_cells // 2)
            n_train_keep = max_cells - n_val_keep

            val_idx_all = np.where(val_mask)[0]
            train_idx = np.where(train_mask)[0]

            val_sub_idx = rng.choice(val_idx_all, size=n_val_keep, replace=False)
            train_sub_idx = rng.choice(train_idx, size=min(n_train_keep, len(train_idx)), replace=False)

            keep_idx = np.sort(np.concatenate([train_sub_idx, val_sub_idx]))
            adata_sub = adata[keep_idx].copy()
            train_mask_sub = adata_sub.obs[f'split{i}'] == 'train'
            val_mask_sub   = adata_sub.obs[f'split{i}'] == 'val'
            print(f'  Subsampled {n_total} → {len(adata_sub)} cells for MELD graph')
        else:
            adata_sub = adata
            train_mask_sub = train_mask
            val_mask_sub   = val_mask

        X = adata_sub.obsm[use_rep]
        if use_rep == 'X_pca':
            X = X[:, :n_pcs]

        G = gt.Graph(X, knn=knn, n_jobs=n_jobs, verbose=False)

        # ----- Step 2: run MELD with train sample labels only -----
        sample_labels = adata_sub.obs[sample_key].copy().astype(str)
        sample_labels[val_mask_sub] = '__val__'

        meld_op = meld.MELD(beta=beta, n_jobs=n_jobs)
        sample_densities = meld_op.fit_transform(G, sample_labels=sample_labels.values)

        train_sample_cols = [c for c in sample_densities.columns if c != '__val__']
        sample_densities = sample_densities[train_sample_cols]

        sample_likelihoods = meld.utils.normalize_densities(sample_densities)

        # Map train samples → condition
        sample_to_condition = (
            adata_sub.obs[train_mask_sub][[sample_key, condition_key]]
            .drop_duplicates()
            .set_index(sample_key)[condition_key]
            .to_dict()
        )

        # Condition likelihood = sum of sample likelihoods for that condition
        condition_likelihoods = pd.DataFrame(index=sample_likelihoods.index)
        for cond in conditions:
            samples_of_cond = [s for s, c in sample_to_condition.items() if c == cond and s in sample_likelihoods.columns]
            if samples_of_cond:
                condition_likelihoods[cond] = sample_likelihoods[samples_of_cond].sum(axis=1)
            else:
                condition_likelihoods[cond] = 0.0

        # Re-normalise so condition likelihoods sum to 1
        row_sums = condition_likelihoods.sum(axis=1).values
        row_sums[row_sums == 0] = 1
        condition_likelihoods = condition_likelihoods.div(row_sums, axis=0)

        # ----- Step 3: sample-level prediction for val samples -----
        val_idx = np.where(val_mask_sub.values)[0]
        val_obs = adata_sub.obs[val_mask_sub].copy()
        val_obs['_pred_cond'] = condition_likelihoods.iloc[val_idx].idxmax(axis=1).values

        val_samples = np.unique(val_obs[sample_key])
        y_true, y_pred = [], []

        for sample in val_samples:
            smask = val_obs[sample_key] == sample
            # Mean condition likelihood across cells, then argmax
            mean_likelihoods = val_obs.loc[smask, '_pred_cond'].value_counts()
            pred = mean_likelihoods.idxmax()
            true_cond = val_obs.loc[smask, condition_key].iloc[0]
            y_true.append(true_cond)
            y_pred.append(pred)

        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        df = pd.DataFrame(report).T
        df['split'] = i
        df['method'] = method
        dfs.append(df)

        print(f'Val accuracy (MELD) = {report["accuracy"]:.4f}')
        print('===========================')

    return pd.concat(dfs)
