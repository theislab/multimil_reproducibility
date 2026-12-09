"""
Standalone script: MultiMIL label-permutation negative control.


Results are appended to permutation_results/perm_results.pkl after every run,
so the job is safe to interrupt and resume.
"""

import argparse
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

# ── fix anndata / mudata version conflict ─────────────────────────────────────
import subprocess
subprocess.run(
    ["pip", "install", "mudata==0.2.4", "--no-deps", "-q"],
    check=False,
)

import anndata  # noqa: E402 (re-import after potential downgrade)
import scanpy as sc
import scvi
import multimil as mtm
from sklearn.metrics import accuracy_score

print(f"anndata:   {anndata.__version__}")
print(f"scvi:      {scvi.__version__}")
print(f"multimil:  {mtm.__version__}")


# ── argument parsing ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="MultiMIL permutation negative control")
    p.add_argument("--n_permutations", type=int, default=10,
                   help="Total number of permutation runs (default: 10)")
    p.add_argument("--split_idx", type=int, default=0,
                   help="Which CV split to use for each permutation (0-4, default: 0)")
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--scoring", type=str, default="gated_attn")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ── paths ─────────────────────────────────────────────────────────────────────
DATA_ROOT = Path(
    "/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya"
    "/multimil_reproducibility/pipeline_mil"
)
EMBED_PATH = DATA_ROOT / "data/pp/hlca_healthy_ipf_embed_balanced.h5ad"
OUT_DIR    = Path("/ictstr01/home/icb/julia.beckmann/code/multiMIL/permutation_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_KEY    = "sample"
CONDITION_KEY = "lung_condition_coarse"


# ── helper functions ──────────────────────────────────────────────────────────
def permute_sample_labels(adata, condition_key, sample_key, rng):
    sample_to_label = adata.obs.groupby(sample_key)[condition_key].first()
    shuffled    = rng.permutation(sample_to_label.values)
    permuted_map = pd.Series(shuffled, index=sample_to_label.index)
    adata_perm  = adata.copy()
    adata_perm.obs["condition_permuted"] = (
        adata_perm.obs[sample_key].map(permuted_map).astype("category")
    )
    return adata_perm, permuted_map


def train_multimil_one_split(
    adata_input, condition_key, sample_key,
    split_idx, lr, batch_size, max_epochs, scoring, checkpoint_dir,
):
    split_col = f"split{split_idx}"
    adata_train = adata_input[adata_input.obs[split_col] == "train"].copy()
    adata_val   = adata_input[adata_input.obs[split_col] == "val"].copy()

    adata_train = adata_train[adata_train.obs[sample_key].sort_values().index].copy()
    adata_val   = adata_val[adata_val.obs[sample_key].sort_values().index].copy()

    mtm.model.MILClassifier.setup_anndata(
        adata_train,
        categorical_covariate_keys=[sample_key, condition_key],
    )
    mil = mtm.model.MILClassifier(
        adata_train,
        classification=[condition_key],
        sample_key=sample_key,
        class_loss_coef=1.0,
        scoring=scoring,
    )

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    mil.train(
        lr=lr,
        batch_size=batch_size,
        path_to_checkpoints=str(checkpoint_dir),
        max_epochs=max_epochs,
        save_checkpoint_every_n_epochs=max_epochs,
    )
    mil.is_trained_ = True
    mil.get_model_output(batch_size=batch_size)

    new_model = mtm.model.MILClassifier.load_query_data(adata_val, reference_model=mil)
    new_model.is_trained_ = True
    new_model.get_model_output(adata_val, batch_size=batch_size)

    pred_col = f"predicted_{condition_key}"
    accuracy = accuracy_score(adata_val.obs[condition_key], adata_val.obs[pred_col])
    return adata_train, adata_val, accuracy


def compute_macrophage_metrics(adata_train, condition_key, top_pct=0.10):
    nan_dict = {k: np.nan for k in
                ["mac_fraction_top", "mac_mean_attn", "all_mean_attn", "attn_enrichment"]}
    if "cell_attn" not in adata_train.obs.columns:
        return nan_dict

    ipf = adata_train[adata_train.obs[condition_key] == "IPF"]
    if len(ipf) == 0:
        return nan_dict

    attn   = ipf.obs["cell_attn"].values
    is_mac = (ipf.obs["celltype"] == "Macrophages").values
    threshold = np.quantile(attn, 1 - top_pct)
    top_mask  = attn >= threshold

    mac_mean = attn[is_mac].mean() if is_mac.sum() > 0 else np.nan
    all_mean = attn.mean()
    return {
        "mac_fraction_top": float(is_mac[top_mask].mean()),
        "mac_mean_attn":    float(mac_mean),
        "all_mean_attn":    float(all_mean),
        "attn_enrichment":  float(mac_mean / all_mean) if all_mean > 0 else np.nan,
    }


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    torch.set_float32_matmul_precision("medium")
    scvi.settings.seed = args.seed
    np.random.seed(args.seed)

    print(f"\nConfiguration:")
    print(f"  n_permutations : {args.n_permutations}")
    print(f"  split_idx      : {args.split_idx}")
    print(f"  max_epochs     : {args.max_epochs}")
    print(f"  lr             : {args.lr}")
    print(f"  batch_size     : {args.batch_size}")
    print(f"  scoring        : {args.scoring}")
    print(f"  seed           : {args.seed}")
    print(f"  output dir     : {OUT_DIR}")

    # ── load data ─────────────────────────────────────────────────────────────
    print(f"\nLoading {EMBED_PATH} …")
    adata = sc.read(EMBED_PATH)
    print(adata)

    adata.obs["celltype"] = pd.Categorical(np.where(
        adata.obs["core_or_extension"] == "core",
        adata.obs["ann_level_3"].astype(str),
        adata.obs["transf_ann_level_3_label"].astype(str),
    ))

    # ── resume from cache ─────────────────────────────────────────────────────
    results_cache = OUT_DIR / "perm_results.pkl"
    perm_results  = []
    if results_cache.exists():
        with open(results_cache, "rb") as f:
            perm_results = pickle.load(f)
        print(f"\nLoaded {len(perm_results)} cached results. Resuming …")
    else:
        print("\nNo cache found – starting from scratch.")

    n_done = len(perm_results)
    print(f"{args.n_permutations - n_done} permutation(s) remaining.\n")

    # ── permutation loop ──────────────────────────────────────────────────────
    for perm_i in range(n_done, args.n_permutations):
        print(f"\n{'='*60}")
        print(f"Permutation {perm_i + 1} / {args.n_permutations}")
        print(f"{'='*60}")

        rng = np.random.default_rng(args.seed + perm_i)

        adata_perm, permuted_map = permute_sample_labels(
            adata, condition_key=CONDITION_KEY, sample_key=SAMPLE_KEY, rng=rng
        )

        orig_map  = adata.obs.groupby(SAMPLE_KEY)[CONDITION_KEY].first()
        n_changed = int((permuted_map != orig_map).sum())
        print(f"  Samples with changed label: {n_changed} / {len(permuted_map)}")

        adata_perm.obs[CONDITION_KEY] = adata_perm.obs["condition_permuted"]

        split_col = f"split{args.split_idx}"
        val_mask  = adata_perm.obs[split_col] == "val"
        adata_perm.obs.loc[val_mask, CONDITION_KEY] = adata.obs.loc[val_mask, CONDITION_KEY]

        ckpt_dir = OUT_DIR / f"checkpoints/perm_{perm_i:03d}"
        try:
            adata_train_perm, adata_val_perm, acc = train_multimil_one_split(
                adata_perm,
                condition_key=CONDITION_KEY,
                sample_key=SAMPLE_KEY,
                split_idx=args.split_idx,
                lr=args.lr,
                batch_size=args.batch_size,
                max_epochs=args.max_epochs,
                scoring=args.scoring,
                checkpoint_dir=ckpt_dir,
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue

        adata_train_perm.obs[CONDITION_KEY] = adata.obs.loc[
            adata_train_perm.obs_names, CONDITION_KEY
        ]

        mac_metrics = compute_macrophage_metrics(adata_train_perm, CONDITION_KEY)

        result = {
            "perm_idx":          perm_i,
            "accuracy":          acc,
            "n_samples_changed": n_changed,
            **mac_metrics,
        }
        perm_results.append(result)

        print(f"  Accuracy (vs. original labels): {acc:.3f}")
        print(f"  Mac. fraction in top-10% attn:  {mac_metrics['mac_fraction_top']:.4f}")
        print(f"  Attn. enrichment (mac / all):   {mac_metrics['attn_enrichment']:.4f}")

        with open(results_cache, "wb") as f:
            pickle.dump(perm_results, f)
        print(f"  Saved ({len(perm_results)} runs total).")

    print("\nAll permutations complete.")
    print(f"Results saved to {results_cache}")

    # Quick summary
    df = pd.DataFrame(perm_results)
    df.to_csv(OUT_DIR / "permutation_results_table.csv", index=False)
    print("\nSummary:")
    print(df[["accuracy", "mac_fraction_top", "attn_enrichment"]].describe().round(4))


if __name__ == "__main__":
    main()
