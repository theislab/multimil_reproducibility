"""
MELD — returns per-cell DA scores for AUROC evaluation.

Score = condition-C2 likelihood for each cell (from MELD's density estimation).
For >2 conditions, score = likelihood of first non-reference condition minus 0.5.
"""
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def get_cell_scores(adata, X, condition_key, sample_key, params):
    try:
        import meld
        import graphtools as gt
    except ImportError:
        raise ImportError("Install meld and graphtools: pip install meld graphtools")

    knn    = int(params.get("knn", 30))
    beta   = int(params.get("beta", 67))
    n_jobs = int(params.get("n_jobs", 1))

    conditions = sorted(adata.obs[condition_key].unique().tolist())
    sample_labels = adata.obs[sample_key].astype(str).values

    G = gt.Graph(X, knn=knn, n_jobs=n_jobs, verbose=False)

    meld_op = meld.MELD(beta=beta, n_jobs=n_jobs)
    sample_densities = meld_op.fit_transform(G, sample_labels=sample_labels)
    sample_likelihoods = meld.utils.normalize_densities(sample_densities)

    # Map sample → condition
    sample_to_cond = (
        adata.obs[[sample_key, condition_key]]
        .drop_duplicates()
        .set_index(sample_key)[condition_key]
        .to_dict()
    )

    # Condition likelihood per cell
    cond_likelihoods = {}
    for cond in conditions:
        samples = [s for s, c in sample_to_cond.items() if c == cond and s in sample_likelihoods.columns]
        if samples:
            cond_likelihoods[cond] = sample_likelihoods[samples].sum(axis=1).values
        else:
            cond_likelihoods[cond] = np.zeros(len(adata))

    # Return P(C2) - 0.5 so that score is centred at 0
    # (positive = enriched in C2, negative = enriched in C1)
    c2 = conditions[1] if len(conditions) >= 2 else conditions[0]
    return cond_likelihoods[c2] - 0.5
