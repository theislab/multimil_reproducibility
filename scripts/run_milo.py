"""
Milo — returns per-cell DA scores for AUROC evaluation.

Score = mean logFC of all k-nearest neighbourhoods containing the cell,
weighted inversely by SpatialFDR (lower FDR = higher weight).
Cells not in any neighbourhood get score 0.
"""
import sys
import os
import numpy as np
import scanpy as sc
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))


def get_cell_scores(adata, X, condition_key, sample_key, params):
    k      = int(params.get("k", 30))
    prop   = float(params.get("prop", 0.1))
    n_jobs = int(params.get("n_jobs", 1))

    from milo_standalone import MiloStandalone

    sc.settings.n_jobs = n_jobs
    adata_tmp = adata.copy()
    adata_tmp.obsm["_X_da"] = X
    sc.pp.neighbors(adata_tmp, n_neighbors=k, use_rep="_X_da")

    conditions = sorted(adata_tmp.obs[condition_key].unique().tolist())
    if len(conditions) != 2:
        # Milo is pairwise; return zeros
        print(f"Milo: skipping — {len(conditions)} conditions (need 2)")
        return np.zeros(len(adata_tmp))

    adata_tmp.obs[condition_key] = pd.Categorical(
        adata_tmp.obs[condition_key], categories=conditions
    )

    milo = MiloStandalone()
    mdata = milo.load(adata_tmp)
    milo.make_nhoods(adata_tmp, prop=prop)
    mdata = milo.count_nhoods(adata_tmp, sample_col=sample_key)
    milo.da_nhoods(mdata, design=f"~{condition_key}")

    da_res = mdata["milo"].var
    logfc   = da_res["logFC"].values
    fdr     = da_res["SpatialFDR"].values

    # Nhoods filtered out by pertpy (zero counts in kept samples) get NaN logFC/FDR.
    # Replace with 0-weight so they don't corrupt the per-cell aggregation via
    # NaN propagation (NaN > 0 == False → those cells silently get score 0).
    logfc_safe   = np.where(np.isfinite(logfc), logfc, 0.0)
    weights_safe = np.where(np.isfinite(fdr), 1.0 / (fdr + 1e-10), 0.0)

    nhoods = adata_tmp.obsm.get("nhoods")
    if nhoods is None:
        return np.zeros(len(adata_tmp))

    if hasattr(nhoods, "toarray"):
        nhoods_dense = nhoods.toarray()
    else:
        nhoods_dense = np.asarray(nhoods)

    # Weighted mean logFC per cell
    w_logfc     = logfc_safe[np.newaxis, :] * weights_safe[np.newaxis, :]
    w_sum       = (nhoods_dense * weights_safe[np.newaxis, :]).sum(axis=1)
    cell_scores = np.where(
        w_sum > 0,
        (nhoods_dense * w_logfc).sum(axis=1) / (w_sum + 1e-10),
        0.0,
    )
    return cell_scores
