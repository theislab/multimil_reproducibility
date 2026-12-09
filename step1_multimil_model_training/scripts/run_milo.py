"""
Milo differential abundance method adapted for sample-level condition classification.

Strategy per CV split:
1. Build KNN graph and run Milo DA testing on train samples only.
2. For each train cell, derive a DA direction from its neighbourhood (logFC, SpatialFDR).
3. For val cells, transfer DA scores from nearest train neighbours via KNN.
4. Predict the condition of each val sample by majority vote over its cells.

Uses milo_standalone.py (no pertpy/rpy2 dependency) with pydeseq2 for DA testing.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import scanpy as sc
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings('ignore')


def _cell_da_scores(train_adata, condition_key, sample_key, k, prop, n_pcs, use_rep, fdr_threshold):
    """Run Milo on train_adata, return per-cell DA score (-1, 0, +1)."""
    from milo_standalone import MiloStandalone

    milo = MiloStandalone()

    # Build KNN graph on train cells
    sc.pp.neighbors(train_adata, n_neighbors=k, use_rep=use_rep, n_pcs=n_pcs)

    # Milo setup
    mdata = milo.load(train_adata)
    milo.make_nhoods(train_adata, prop=prop)
    mdata = milo.count_nhoods(train_adata, sample_col=sample_key)

    # DA testing — pydeseq2 (pure Python, no rpy2 required)
    milo.da_nhoods(mdata, design=f"~{condition_key}")

    da_res = mdata["milo"].var  # one row per neighbourhood
    logfc = da_res["logFC"].values
    fdr = da_res["SpatialFDR"].values

    # +1 = enriched in condition[1] (positive logFC), -1 = depleted, 0 = not DA
    da_dir = np.where(
        (fdr < fdr_threshold) & (logfc > 0), 1.0,
        np.where((fdr < fdr_threshold) & (logfc < 0), -1.0, 0.0)
    )

    # nhoods matrix: cells x nhoods (binary membership)
    nhoods_mat = train_adata.obsm.get("nhoods")  # scipy sparse or ndarray

    if nhoods_mat is not None:
        # Convert to dense if sparse
        if hasattr(nhoods_mat, "toarray"):
            nhoods_dense = nhoods_mat.toarray()
        else:
            nhoods_dense = np.array(nhoods_mat)

        # Each cell gets the mean DA direction of its neighbourhoods
        row_sums = nhoods_dense.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # avoid division by zero
        cell_da = (nhoods_dense * da_dir[np.newaxis, :]).sum(axis=1) / row_sums[:, 0]
    else:
        # Fallback: uniform score
        cell_da = np.zeros(len(train_adata))

    return cell_da


def run_milo(adata, sample_key, condition_key, n_splits, params, method, label_key, **kwargs):
    k = int(params.get('k', 30))
    prop = float(params.get('prop', 0.1))
    use_rep = params.get('use_rep', 'X_pca')
    n_pcs = int(params.get('n_pcs', 30))
    fdr_threshold = float(params.get('fdr_threshold', 0.1))

    # If the requested representation is not in obsm, copy .X into it.
    # Handles HLCA (embedding in .X, no X_pca) and PBMC (scVI in .X, no X_scVI).
    if use_rep not in adata.obsm:
        import scipy.sparse as sp
        X_raw = adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X)
        adata.obsm[use_rep] = X_raw
        print(f"Note: '{use_rep}' not in obsm — copied .X (shape {X_raw.shape})")

    conditions = sorted(np.unique(adata.obs[condition_key]).tolist())
    if len(conditions) != 2:
        # Milo is pairwise; skip gracefully for >2 conditions in the accuracy benchmark
        print(f"Milo skipped: requires exactly 2 conditions, found {conditions}.")
        dummy = pd.DataFrame({
            'precision': [np.nan], 'recall': [np.nan], 'f1-score': [np.nan],
            'support': [0], 'split': [0], 'method': [method],
        })
        return dummy

    # Make condition_key categorical with a consistent reference level
    adata.obs[condition_key] = pd.Categorical(adata.obs[condition_key], categories=conditions)

    dfs = []

    for i in range(n_splits):
        print(f'Processing split = {i}...')

        train = adata[adata.obs[f'split{i}'] == 'train'].copy()
        val = adata[adata.obs[f'split{i}'] == 'val'].copy()

        # ----- Step 1: Milo DA on train -----
        cell_da_train = _cell_da_scores(
            train, condition_key, sample_key,
            k=k, prop=prop, n_pcs=n_pcs, use_rep=use_rep,
            fdr_threshold=fdr_threshold
        )

        # ----- Step 2: transfer DA scores to val cells via KNN -----
        X_train = train.obsm[use_rep]
        X_val = val.obsm[use_rep]
        if use_rep == 'X_pca':
            X_train = X_train[:, :n_pcs]
            X_val = X_val[:, :n_pcs]

        nn = NearestNeighbors(n_neighbors=k, algorithm='auto')
        nn.fit(X_train)
        _, indices = nn.kneighbors(X_val)

        # Mean DA score from k nearest train neighbours
        val_cell_da = np.array([cell_da_train[indices[c, :]].mean() for c in range(len(val))])

        # ----- Step 3: sample-level prediction -----
        val_samples = np.unique(val.obs[sample_key])
        y_true, y_pred = [], []

        for sample in val_samples:
            mask = (val.obs[sample_key] == sample).values
            mean_da = val_cell_da[mask].mean()
            # positive mean → enriched in conditions[1]; negative → conditions[0]
            pred = conditions[1] if mean_da > 0 else conditions[0]
            true_cond = val.obs.loc[val.obs[sample_key] == sample, condition_key].iloc[0]
            y_true.append(true_cond)
            y_pred.append(pred)

        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        df = pd.DataFrame(report).T
        df['split'] = i
        df['method'] = method
        dfs.append(df)

        print(f'Val accuracy (Milo) = {report["accuracy"]:.4f}')
        print('===========================')

    return pd.concat(dfs)
