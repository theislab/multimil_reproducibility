"""
multiMIL — returns per-cell DA scores for AUROC evaluation.

Per-cell DA score = attention weight from the trained MIL model (adata.obs['cell_attn']).
High attention = cell is informative for condition classification = likely DA.

Correct API (from multimil/model/_mil.py):
  1. MILClassifier.setup_anndata(adata, categorical_covariate_keys=[sample_key, condition_key])
  2. model = MILClassifier(adata, sample_key=sample_key, classification=[condition_key], scoring='gated_attn')
  3. model.train(...)
  4. model.get_model_output(adata)  → writes adata.obs['cell_attn']
"""
import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# Probe GPU. Always test regardless of CUDA_VISIBLE_DEVICES (SLURM sets it to
# "0" even on nodes whose driver is incompatible with the installed PyTorch).
try:
    import torch as _t
    _t.zeros(1).cuda()
    del _t
    _ACCELERATOR = "gpu"
except Exception as _e:
    print(f"GPU unavailable ({_e}), falling back to CPU.")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _ACCELERATOR = "cpu"


def get_cell_scores(adata, X, condition_key, sample_key, params):
    try:
        from multimil.model import MILClassifier
    except ImportError:
        raise ImportError("Install multiMIL: pip install multimil")

    import scipy.sparse as sp
    import anndata as ad

    max_epochs = int(params.get("max_epochs", 200))
    lr         = float(params.get("learning_rate", 0.0001))
    batch_size = int(params.get("batch_size", 256))

    # Build a fresh AnnData with the embedding as .X
    adata_tmp = ad.AnnData(
        X=sp.csr_matrix(X.astype("float32")),
        obs=adata.obs[[sample_key, condition_key]].copy(),
    )

    # Both sample_key and condition_key must be registered as categorical covariates.
    # sample_key is used for MIL grouping; condition_key is the classification target.
    MILClassifier.setup_anndata(
        adata_tmp,
        categorical_covariate_keys=[sample_key, condition_key],
    )

    model = MILClassifier(
        adata_tmp,
        sample_key=sample_key,
        classification=[condition_key],
        scoring="gated_attn",   # enables per-cell attention → adata.obs['cell_attn']
    )

    # early_stopping_monitor must be 'train_loss' (always available) rather than
    # the default 'accuracy_validation', which isn't computed when the validation
    # split ends up with 0 or 1 samples (happens for datasets with ≤6 samples).
    model.train(
        max_epochs=max_epochs,
        lr=lr,
        batch_size=batch_size,
        train_size=0.9,
        early_stopping=True,
        early_stopping_monitor="train_loss",
    )

    # Writes attention scores to adata_tmp.obs['cell_attn']
    model.get_model_output(adata_tmp)

    if "cell_attn" not in adata_tmp.obs.columns:
        print("multiMIL: 'cell_attn' not found in obs (scoring may not be gated_attn). Returning zeros.")
        return np.zeros(len(adata_tmp))

    attn = adata_tmp.obs["cell_attn"].values.astype(float)

    # Gated attention is softmax-normalized within each sample bag, so raw weights
    # carry no condition direction. Multiply by +1 for C2 cells, -1 for C1 cells
    # so that high attention in C2 samples scores positive (matches signed-score
    # convention used by Milo/MELD/DA-seq and the one-sided PosLFC ground truth).
    conditions_sorted = sorted(adata_tmp.obs[condition_key].unique().tolist())
    cond_vals = adata_tmp.obs[condition_key].values
    cond_sign = np.where(cond_vals == conditions_sorted[-1], 1.0, -1.0)
    return attn * cond_sign


def get_both_scores(adata, X, condition_key, sample_key, params):
    """Train multiMIL once and return both (attn_score, bagprob_score).

    attn_score   — attention × cond_sign (existing metric)
    bagprob_score — P(C2|bag) − 0.5 per cell (bag-level classification probability)
                    Non-circular: model must learn from features which bags are C2.
                    Returns None if obsm key not found.
    """
    try:
        from multimil.model import MILClassifier
    except ImportError:
        raise ImportError("Install multiMIL: pip install multimil")

    import scipy.sparse as sp
    import anndata as ad

    max_epochs = int(params.get("max_epochs", 200))
    lr         = float(params.get("learning_rate", 0.0001))
    batch_size = int(params.get("batch_size", 256))

    adata_tmp = ad.AnnData(
        X=sp.csr_matrix(X.astype("float32")),
        obs=adata.obs[[sample_key, condition_key]].copy(),
    )
    MILClassifier.setup_anndata(
        adata_tmp,
        categorical_covariate_keys=[sample_key, condition_key],
    )
    model = MILClassifier(
        adata_tmp,
        sample_key=sample_key,
        classification=[condition_key],
        scoring="gated_attn",
    )
    model.train(
        max_epochs=max_epochs,
        lr=lr,
        batch_size=batch_size,
        train_size=0.9,
        early_stopping=True,
        early_stopping_monitor="train_loss",
    )
    model.get_model_output(adata_tmp)

    conditions_sorted = sorted(adata_tmp.obs[condition_key].unique().tolist())
    cond_vals = adata_tmp.obs[condition_key].values
    cond_sign = np.where(cond_vals == conditions_sorted[-1], 1.0, -1.0)

    # ── attention score (existing) ────────────────────────────────────────────
    if "cell_attn" not in adata_tmp.obs.columns:
        print("multiMIL: 'cell_attn' not found. Returning zeros for attention score.")
        attn_score = np.zeros(len(adata_tmp))
    else:
        attn_score = adata_tmp.obs["cell_attn"].values.astype(float) * cond_sign

    # ── bag probability score (new) ───────────────────────────────────────────
    pred_key = f"full_predictions_{condition_key}"
    bagprob_score = None
    found_key = None
    for k in adata_tmp.obsm.keys():
        if "full_predictions" in k:
            found_key = k
            break
    if pred_key in adata_tmp.obsm:
        found_key = pred_key

    if found_key is not None:
        pred_mat = np.array(adata_tmp.obsm[found_key])
        if pred_mat.ndim == 2 and pred_mat.shape[1] >= 2:
            # Diagnose column-to-condition mapping
            print(f"  '{found_key}' shape={pred_mat.shape}, "
                  f"val_range=[{pred_mat.min():.3f}, {pred_mat.max():.3f}]")
            print(f"  Column means: {[f'{pred_mat[:,i].mean():.3f}' for i in range(pred_mat.shape[1])]}")
            for ci, cname in enumerate(conditions_sorted):
                mask = cond_vals == cname
                col_means = [f'{pred_mat[mask, i].mean():.3f}' for i in range(pred_mat.shape[1])]
                print(f"  {cname:20s} n={mask.sum():6d} col_means={col_means}")
            # conditions_sorted[-1] = C2 (alphabetically last); its column should have
            # highest mean for C2 cells. Use that column (try -1, fall back to 0 if inverted).
            c2_mask = cond_vals == conditions_sorted[-1]
            col_c2_means = [pred_mat[c2_mask, i].mean() for i in range(pred_mat.shape[1])]
            best_col = int(np.argmax(col_c2_means))
            print(f"  C2='{conditions_sorted[-1]}': col_means={[f'{v:.3f}' for v in col_c2_means]}"
                  f" → using column {best_col} (highest P(C2))")
            # Use bag-level mean: full_predictions_ is attention-modulated per cell,
            # so cells with high attention get inflated P(C2). Average within each bag
            # to get a consistent bag-level score assigned uniformly to all cells in it.
            sample_ids = adata_tmp.obs[sample_key].values
            bag_mean = np.zeros(len(adata_tmp))
            for sid in np.unique(sample_ids):
                mask_bag = sample_ids == sid
                bag_mean[mask_bag] = pred_mat[mask_bag, best_col].mean()
            bagprob_score = bag_mean - 0.5
            print(f"  bagprob (bag-mean) mean={bagprob_score.mean():.4f}")
        else:
            print(f"  '{found_key}' has unexpected shape {pred_mat.shape}; "
                  f"skipping bag probability.")
    else:
        print(f"  Bag probability key not found in obsm. "
              f"Available keys: {list(adata_tmp.obsm.keys())}")

    return attn_score, bagprob_score


def get_both_scores_pretrained(adata, condition_key, sample_key,
                                pretrained_adata_path, pretrained_model_dir):
    """Use pre-trained multiMIL weights instead of training from scratch.

    Used for HLCA (450k cells) where fresh training fails to converge.
    The published 94.1% bag accuracy used these pre-trained weights.

    attn_score   — cell_attn from adata_both (ensemble avg across 5 CV splits)
    bagprob_score — P(C2|bag)−0.5, from split-0 checkpoint inference (train)
                    + load_query_data inference (val)
    """
    import scanpy as sc
    import pandas as pd

    conditions_sorted = sorted(adata.obs[condition_key].unique().tolist())
    cond_vals = adata.obs[condition_key].values
    cond_sign = np.where(cond_vals == conditions_sorted[-1], 1.0, -1.0)

    # ── attention: ensemble cell_attn from pre-saved adata_both ──────────────
    print(f"  Loading pre-saved adata_both from {pretrained_adata_path}", flush=True)
    adata_both = sc.read_h5ad(pretrained_adata_path)

    if 'cell_attn' not in adata_both.obs.columns:
        print("  cell_attn not found in adata_both — returning zeros", flush=True)
        attn_score = np.zeros(len(adata))
    else:
        attn = adata_both.obs['cell_attn'].reindex(adata.obs_names).values.astype(float)
        attn_score = attn * cond_sign
        print(f"  attn loaded: n={len(attn)}, range=[{np.nanmin(attn):.5f}, {np.nanmax(attn):.5f}]",
              flush=True)

    # ── bagprob: load split-0 checkpoint, run train+query inference ──────────
    bagprob_score = None
    try:
        from multimil.model import MILClassifier
        import torch

        split_col = 'split0'
        if split_col not in adata_both.obs.columns:
            raise KeyError(f"'{split_col}' not found in adata_both.obs — cannot split train/val")

        train_mask = adata_both.obs[split_col] == 'train'
        train_ad = adata_both[train_mask].copy()
        val_ad   = adata_both[~train_mask].copy()

        # Sort by sample as the original benchmark did
        train_ad = train_ad[train_ad.obs[sample_key].sort_values().index].copy()

        MILClassifier.setup_anndata(
            train_ad,
            categorical_covariate_keys=[sample_key, condition_key],
        )
        mil = MILClassifier(
            train_ad,
            sample_key=sample_key,
            classification=[condition_key],
            scoring='gated_attn',
        )

        # Load split-0 checkpoint weights
        ckpt_dir = os.path.join(pretrained_model_dir, '0', 'checkpoints')
        ckpt_files = sorted(f for f in os.listdir(ckpt_dir) if f.endswith('.ckpt'))
        if not ckpt_files:
            raise FileNotFoundError(f"No .ckpt files in {ckpt_dir}")
        ckpt_path = os.path.join(ckpt_dir, ckpt_files[0])
        print(f"  Loading checkpoint: {os.path.basename(ckpt_path)}", flush=True)

        state_dict = torch.load(ckpt_path, map_location='cpu')['state_dict']
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        mil.module.load_state_dict(state_dict, strict=False)
        mil.is_trained_ = True

        mil.get_model_output(train_ad, batch_size=256)

        # Val cells as query
        val_ad = val_ad[val_ad.obs[sample_key].sort_values().index].copy()
        query_model = MILClassifier.load_query_data(val_ad, reference_model=mil)
        query_model.is_trained_ = True
        query_model.get_model_output(val_ad, batch_size=256)

        # Combine predictions aligned to adata.obs_names
        pred_key = f'full_predictions_{condition_key}'
        combined_pred = pd.Series(np.nan, index=adata_both.obs_names)

        for split_ad, label in [(train_ad, 'train'), (val_ad, 'val')]:
            if pred_key not in split_ad.obsm:
                print(f"  {label}: '{pred_key}' missing in obsm; keys={list(split_ad.obsm.keys())}",
                      flush=True)
                continue
            mat = np.array(split_ad.obsm[pred_key])
            c2_mask_s = split_ad.obs[condition_key].values == conditions_sorted[-1]
            col_c2_means = [mat[c2_mask_s, i].mean() for i in range(mat.shape[1])]
            best_col = int(np.argmax(col_c2_means))
            print(f"  {label}: shape={mat.shape}, col_C2_means={[f'{v:.3f}' for v in col_c2_means]}"
                  f" → col {best_col}", flush=True)
            # Use bag-level mean so all cells in the same bag get consistent scores
            sids = split_ad.obs[sample_key].values
            bag_col = np.zeros(len(split_ad))
            for sid in np.unique(sids):
                m = sids == sid
                bag_col[m] = mat[m, best_col].mean()
            combined_pred.loc[split_ad.obs_names] = bag_col

        bagprob_vals = combined_pred.reindex(adata.obs_names).values.astype(float)
        bagprob_score = bagprob_vals - 0.5
        print(f"  bagprob: mean={np.nanmean(bagprob_score):.4f}, "
              f"range=[{np.nanmin(bagprob_score):.4f}, {np.nanmax(bagprob_score):.4f}]",
              flush=True)

    except Exception as exc:
        print(f"  bagprob from pretrained failed: {exc}", flush=True)
        bagprob_score = None

    return attn_score, bagprob_score
