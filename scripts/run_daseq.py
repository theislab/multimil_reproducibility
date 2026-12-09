"""
DA-seq — returns per-cell DA scores for AUROC evaluation.

Score = mean predicted probability of condition C2 across all k values in k_list.
Range [0, 1]; 0.5 = no DA; <0.5 = enriched in C1; >0.5 = enriched in C2.
Shifted by -0.5 so that the score is centred at 0.
"""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")


def get_cell_scores(adata, X, condition_key, sample_key, params):
    k_list = params.get("k_list", [10, 20, 30, 40, 50])
    if isinstance(k_list, str):
        k_list = [int(x) for x in k_list.strip("[]").split(",")]
    n_jobs = int(params.get("n_jobs", 1))

    conditions = sorted(adata.obs[condition_key].unique().tolist())
    le = LabelEncoder().fit(conditions)
    y = le.transform(adata.obs[condition_key].values)

    if len(conditions) != 2:
        # Multi-class: use max probability of non-reference class
        prob_sum = np.zeros((len(X), len(conditions)))
        for k in k_list:
            clf = KNeighborsClassifier(n_neighbors=k, n_jobs=n_jobs)
            clf.fit(X, y)
            prob_sum += clf.predict_proba(X)
        prob_sum /= len(k_list)
        return prob_sum.max(axis=1) - 1.0 / len(conditions)

    # Binary case
    score_sum = np.zeros(len(X))
    for k in k_list:
        clf = KNeighborsClassifier(n_neighbors=k, n_jobs=n_jobs)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        score_sum += proba[:, 1] if proba.shape[1] == 2 else proba[:, 0]

    return score_sum / len(k_list) - 0.5
