"""Shared utilities for the DA benchmark pipeline."""
import hashlib
import itertools
import yaml
import numpy as np
import pandas as pd


# ── Hashing ──────────────────────────────────────────────────────────────────

def create_hash(string: str, digest_size: int = 5) -> str:
    return hashlib.blake2b(string.encode(), digest_size=digest_size).hexdigest()


# ── Task generation ───────────────────────────────────────────────────────────

def create_tasks_df(config_path: str, save: str | None = None) -> pd.DataFrame:
    """
    Generate a flat DataFrame of all (dataset × target × da_ratio × seed × method)
    combinations. Each row has a unique hash used as Snakemake wildcard.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    rows = []
    for ds_name, ds_cfg in cfg["DATASETS"].items():
        for method_name, method_cfg in cfg["METHODS"].items():
            for da_ratio in cfg["DA_RATIOS"]:
                for seed in range(cfg["N_SEEDS"]):
                    key = f"{ds_name}_{method_name}_{da_ratio}_{seed}"
                    h = create_hash(key)
                    rows.append({
                        "hash": h,
                        "dataset": ds_name,
                        "method": method_name,
                        "da_ratio": da_ratio,
                        "seed": seed,
                        "dataset_path": ds_cfg["path"],
                        "use_rep": ds_cfg["use_rep"],
                        "n_pcs": "None" if ds_cfg.get("n_pcs") is None else ds_cfg.get("n_pcs"),
                        "condition_key": ds_cfg["condition_key"],
                        "sample_key": ds_cfg["sample_key"],
                        "cell_type_key": ds_cfg["cell_type_key"],
                        "method_params": str(method_cfg.get("params", {})),
                        "method_script": method_cfg["script"],
                        "method_lang": method_cfg["lang"],
                        "dataset_type": ds_cfg.get("type", "real"),
                        "n_samples_per_cond": ds_cfg.get("n_samples_per_cond", 0),
                    })

    df = pd.DataFrame(rows)
    if save:
        df.to_csv(save, sep="\t", index=False)
    return df


# ── Ground-truth DA label generation (Yi et al. 2024, Eq. 1-2) ───────────────

def generate_gt_labels(
    X: np.ndarray,
    cell_types: np.ndarray,
    target: str,
    da_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate per-cell ground-truth DA labels for a target cell population.

    Parameters
    ----------
    X : (n_cells, n_features) embedding array
    cell_types : (n_cells,) string array of cell type labels
    target : name of the target (DA) cell population
    da_ratio : pDA — maximal enrichment of condition C2 in target cells (0.75, 0.85, 0.95)
    seed : random seed for reproducibility

    Returns
    -------
    gt_labels : (n_cells,) array with values 'NegLFC', 'PosLFC', 'NotDA'
    P_C2 : (n_cells,) condition-C2 probability for each cell
    """
    rng = np.random.default_rng(seed)
    target_mask = cell_types == target

    if target_mask.sum() == 0:
        raise ValueError(f"Target population '{target}' not found in cell_types.")

    # Distance from each cell to centroid of target population
    centroid = X[target_mask].mean(axis=0)
    dist = np.linalg.norm(X - centroid, axis=1)

    # Proximity: closer = higher; normalize to (eps, 1-eps) to allow logit
    prox = 1.0 - (dist - dist.min()) / (dist.max() - dist.min() + 1e-10)
    prox = np.clip(prox, 1e-6, 1 - 1e-6)

    # Logit-transform → w_i
    w = np.log(prox) - np.log(1 - prox)

    # Eq. 1: P(C2)_i = normalize(w_i) * (pDA - 0.5) + 0.5
    w_norm = (w - w.min()) / (w.max() - w.min() + 1e-10)
    P_C2 = w_norm * (da_ratio - 0.5) + 0.5

    # Eq. 2: threshold t = proportion of target cells.
    # Use percentile-based cutoffs so that DA labels always exist even when the
    # P_C2 range [0.5, da_ratio] doesn't overlap the absolute thresholds t / 1-t
    # (which happens for small target populations at low da_ratio).
    t = target_mask.mean()
    t_eff = max(float(t), 0.05)  # at least 5 % labeled as DA
    pos_cutoff = np.percentile(P_C2, 100 * (1 - t_eff))
    # P_C2 ∈ [0.5, da_ratio] always (w_norm ≥ 0), so NegLFC is meaningless — PosLFC only
    gt_labels = np.where(P_C2 > pos_cutoff, "PosLFC", "NotDA")

    return gt_labels, P_C2


# ── Condition resampling for synthetic datasets ───────────────────────────────

def resample_conditions(
    P_C2: np.ndarray,
    n_samples_per_cond: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Re-assign cells to samples/conditions using P_C2 as per-cell C2 probability.

    Each cell is assigned to C2 with probability P_C2 (Bernoulli draw), then
    uniformly allocated to one of n_samples_per_cond samples within that condition.
    C1 samples are named S1..S{n}, C2 samples are S{n+1}..S{2n}.

    This injects the DA signal described in Yi et al. 2024: cells near the target
    population (high P_C2) end up enriched in C2.
    """
    rng = np.random.default_rng(seed)
    n_cells = len(P_C2)
    in_c2 = rng.random(n_cells) < P_C2
    sample_within = rng.integers(0, n_samples_per_cond, n_cells)
    sample_idx = np.where(in_c2, n_samples_per_cond + sample_within, sample_within)
    sample_ids = np.array([f"S{i + 1}" for i in sample_idx])
    cond_ids = np.where(in_c2, "C2", "C1")
    return sample_ids, cond_ids


# ── AUROC / AUPRC ────────────────────────────────────────────────────────────

def compute_auroc_auprc(
    da_scores: np.ndarray,
    gt_labels: np.ndarray,
) -> dict:
    """
    Compute AUROC and AUPRC for one-sided (PosLFC only) ground truth.

    GT labels are always 'PosLFC' (enriched in C2) or 'NotDA' — never 'NegLFC',
    because centroid injection only enriches cells near the target in C2.
    Signed scores are used directly: positive = C2-enriched, which is correct.
    Using abs() would incorrectly promote strongly C1-enriched (GT=0) cells.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score

    binary_gt = (gt_labels != "NotDA").astype(int)

    if binary_gt.sum() == 0 or binary_gt.sum() == len(binary_gt):
        return {"auroc": np.nan, "auprc": np.nan}

    valid = np.isfinite(da_scores)
    if valid.sum() < 2:
        return {"auroc": np.nan, "auprc": np.nan}

    auroc = roc_auc_score(binary_gt[valid], da_scores[valid])
    auprc = average_precision_score(binary_gt[valid], da_scores[valid])
    return {"auroc": auroc, "auprc": auprc}


# ── Embedding helpers ─────────────────────────────────────────────────────────

def get_embedding(adata, use_rep, n_pcs: int | None) -> np.ndarray:
    """Extract cell embedding from AnnData. use_rep=None uses .X directly."""
    import scipy.sparse as sp

    if use_rep is None or use_rep not in adata.obsm:
        raw = adata.X
        X = raw.toarray() if sp.issparse(raw) else np.array(raw)
        if use_rep is not None:
            print(f"Note: '{use_rep}' not in obsm — using .X (shape {X.shape})")
    else:
        X = np.array(adata.obsm[use_rep])

    if n_pcs is not None and X.ndim == 2 and X.shape[1] > n_pcs:
        X = X[:, :n_pcs]
    return X


# ── Batch-effect simulation ───────────────────────────────────────────────────

def add_batch_effects(X: np.ndarray, sample_labels: np.ndarray, batch_sd: float, seed: int) -> np.ndarray:
    """
    Simulate batch effects by adding Gaussian noise to each of two randomly
    assigned batches (following Yi et al. 2024 Methods).
    """
    rng = np.random.default_rng(seed)
    samples = np.unique(sample_labels)
    rng.shuffle(samples)
    batch1 = set(samples[: len(samples) // 2])

    X_noisy = X.copy().astype(float)
    for i, s in enumerate(sample_labels):
        noise = rng.normal(0, batch_sd, size=X.shape[1])
        if s in batch1:
            X_noisy[i] += noise
        else:
            X_noisy[i] -= noise
    return X_noisy
