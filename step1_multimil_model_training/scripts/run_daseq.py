"""
DAseq differential abundance method adapted for sample-level condition classification.

DAseq (Zhao et al. 2021, Nature Communications) identifies differentially abundant
cells by training k-nearest-neighbour classifiers at multiple k values and combining
their probability scores.

Strategy per CV split:
1. Train KNN classifiers (at multiple k values) on train cells using their condition label.
2. For each val cell, compute DAseq score = mean predicted probability of condition[1]
   averaged across all k values.
3. For each val sample, predict condition = conditions[1] if mean score > 0.5 else conditions[0].

This implementation is pure Python (sklearn only).

Reference: Zhao et al. (2021) Detection of differentially abundant cell subpopulations
in scRNA-seq data. PNAS 118(22).
"""

import scanpy as sc
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


def _daseq_cell_scores(X_train, y_train, X_val, k_list):
    """
    Compute per-cell DAseq scores for val cells.

    For each k in k_list, train a KNN classifier on train cells, predict
    P(condition=1 | cell) for val cells, then average across k values.

    Returns array of shape (n_val_cells,) with values in [0, 1].
    """
    score_sum = np.zeros(len(X_val))

    for k in k_list:
        clf = KNeighborsClassifier(n_neighbors=k, algorithm='auto', metric='euclidean')
        clf.fit(X_train, y_train)
        # Probability of being class 1 (conditions[1])
        proba = clf.predict_proba(X_val)
        # classes_ is sorted, so index 1 corresponds to label 1
        if proba.shape[1] == 2:
            score_sum += proba[:, 1]
        else:
            score_sum += proba[:, 0]

    return score_sum / len(k_list)


def run_daseq(adata, sample_key, condition_key, n_splits, params, method, label_key, **kwargs):
    use_rep = params.get('use_rep', 'X_pca')
    n_pcs = int(params.get('n_pcs', 30))
    # k_list: multiple neighbourhood sizes for the multi-scale KNN
    k_list_raw = params.get('k_list', '[5, 10, 20, 50, 100]')
    if isinstance(k_list_raw, str):
        k_list = [int(x.strip()) for x in k_list_raw.strip('[]').split(',')]
    else:
        k_list = list(k_list_raw)

    score_threshold = float(params.get('score_threshold', 0.5))

    # If the requested representation is not in obsm, copy .X into it.
    if use_rep not in adata.obsm:
        import scipy.sparse as sp
        X_raw = adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X)
        adata.obsm[use_rep] = X_raw
        print(f"Note: '{use_rep}' not in obsm — copied .X (shape {X_raw.shape})")

    conditions = sorted(np.unique(adata.obs[condition_key]).tolist())
    le = LabelEncoder()
    le.fit(conditions)

    dfs = []

    for i in range(n_splits):
        print(f'Processing split = {i}...')

        train = adata[adata.obs[f'split{i}'] == 'train']
        val = adata[adata.obs[f'split{i}'] == 'val']

        # Feature matrix
        X_train = train.obsm[use_rep]
        X_val = val.obsm[use_rep]
        if use_rep == 'X_pca':
            X_train = X_train[:, :n_pcs]
            X_val = X_val[:, :n_pcs]

        y_train = le.transform(train.obs[condition_key].values)

        val_samples = np.unique(val.obs[sample_key])
        y_true, y_pred = [], []

        if len(conditions) == 2:
            # Original binary DAseq: multi-scale KNN score → threshold
            val_scores = _daseq_cell_scores(X_train, y_train, X_val, k_list)
            val_obs = val.obs.copy()
            val_obs['_daseq_score'] = val_scores

            for sample in val_samples:
                smask = val_obs[sample_key] == sample
                mean_score = val_obs.loc[smask, '_daseq_score'].mean()
                pred = conditions[1] if mean_score > score_threshold else conditions[0]
                true_cond = val_obs.loc[smask, condition_key].iloc[0]
                y_true.append(true_cond)
                y_pred.append(pred)
        else:
            # Multi-class: use multi-scale KNN with majority vote per sample
            from sklearn.neighbors import KNeighborsClassifier
            prob_sum = np.zeros((len(X_val), len(conditions)))
            for k in k_list:
                clf = KNeighborsClassifier(n_neighbors=k)
                clf.fit(X_train, y_train)
                prob_sum += clf.predict_proba(X_val)
            cell_pred_idx = prob_sum.argmax(axis=1)

            val_obs = val.obs.copy()
            val_obs['_daseq_pred'] = le.inverse_transform(cell_pred_idx)

            for sample in val_samples:
                smask = val_obs[sample_key] == sample
                pred = val_obs.loc[smask, '_daseq_pred'].mode()[0]
                true_cond = val_obs.loc[smask, condition_key].iloc[0]
                y_true.append(true_cond)
                y_pred.append(pred)

        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        df = pd.DataFrame(report).T
        df['split'] = i
        df['method'] = method
        dfs.append(df)

        print(f'Val accuracy (DAseq) = {report["accuracy"]:.4f}')
        print('===========================')

    return pd.concat(dfs)
