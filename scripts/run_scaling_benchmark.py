"""
Runtime and memory scaling benchmark — Approach D methods vs. number of cells.

Base dataset: HLCA (450k cells, 30-dim embedding, 134 bags — IPF vs Healthy).
Design:
  - Fix n_bags=8 (4 IPF + 4 Healthy, balanced, first available bags per condition).
  - Scale total cells by subsampling (N < n_base) or upsampling with replacement (N > n_base)
    within those 8 bags, so cells-per-bag = N // 8.
  - Measures wall_time_s and peak_mem_gb for a single method call.
  - Results appended to data/scaling_results.tsv.

Usage:
    python scripts/run_scaling_benchmark.py \
        --method {meld|daseq|milo|multimil} \
        --n_cells {1000|5000|10000|50000|100000|250000|500000|1000000} \
        [--seed 0]

Output TSV columns: method, n_cells, n_bags, cells_per_bag, wall_time_s, peak_mem_gb, seed
"""
import argparse
import os
import time
import resource
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import warnings
warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser()
parser.add_argument('--method',  required=True, choices=['meld', 'daseq', 'milo', 'multimil'])
parser.add_argument('--n_cells', required=True, type=int,
                    help='Target total cell count (across both conditions, 8 bags).')
parser.add_argument('--seed',    type=int, default=0)
parser.add_argument('--outfile', default=None,
                    help='Override output TSV path (default: data/scaling_results_hlca.tsv).')
args = parser.parse_args()

BENCHMARK_DIR = '/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark'
os.chdir(BENCHMARK_DIR)

HLCA_PATH = (
    '/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya'
    '/multimil_reproducibility/pipeline_mil/data/pp'
    '/hlca_healthy_ipf_embed_balanced_final.h5ad'
)
CONDITION_KEY = 'lung_condition_coarse'
SAMPLE_KEY    = 'sample'
DISEASE_COND  = 'IPF'
N_BAGS        = 8       # 4 per condition, fixed for all sizes
OUT_TSV       = args.outfile if args.outfile else 'data/scaling_results_hlca.tsv'

print(f"=== Scaling benchmark: {args.method}, n_cells={args.n_cells}, seed={args.seed} ===",
      flush=True)

# ── Load HLCA and select 8 bags (4 IPF + 4 Healthy) ──────────────────────────
import scanpy as sc
print("Loading HLCA...", flush=True)
adata_full = sc.read_h5ad(HLCA_PATH)
print(f"  {adata_full.n_obs} cells, {adata_full.obs[SAMPLE_KEY].nunique()} bags", flush=True)

rng = np.random.default_rng(args.seed)

selected_samples = []
for cond in ['IPF', 'Healthy']:
    cond_samples = adata_full.obs[SAMPLE_KEY][adata_full.obs[CONDITION_KEY] == cond].unique()
    chosen = rng.choice(cond_samples, size=4, replace=False)
    selected_samples.extend(chosen.tolist())

mask = adata_full.obs[SAMPLE_KEY].isin(selected_samples)
adata_base = adata_full[mask].copy()
del adata_full  # free memory
n_base = adata_base.n_obs
print(f"  Selected {N_BAGS} bags ({N_BAGS//2} per cond): {n_base} cells", flush=True)

# ── Scale to target n_cells by per-bag resampling ────────────────────────────
target_per_bag = args.n_cells // N_BAGS
print(f"  Target: {args.n_cells} cells ({target_per_bag} per bag)", flush=True)

parts = []
for sid in selected_samples:
    bag_mask = adata_base.obs[SAMPLE_KEY] == sid
    bag = adata_base[bag_mask]
    n_bag = bag.n_obs
    if target_per_bag <= n_bag:
        idx = rng.choice(n_bag, size=target_per_bag, replace=False)
    else:
        idx = rng.choice(n_bag, size=target_per_bag, replace=True)
    parts.append(bag[idx].copy())

adata = ad.concat(parts, join='inner')
adata.obs_names_make_unique()
print(f"  Scaled adata: {adata.n_obs} cells", flush=True)

# ── Build embedding matrix (HLCA .X is already 30-dim) ───────────────────────
X = np.array(adata.X.todense() if sp.issparse(adata.X) else adata.X, dtype='float32')
print(f"  Embedding: {X.shape}", flush=True)

# ── Direction flag ────────────────────────────────────────────────────────────
conditions_sorted = sorted(adata.obs[CONDITION_KEY].unique().tolist())
should_negate = (DISEASE_COND != conditions_sorted[-1])

# ── Baseline memory before method ────────────────────────────────────────────
def peak_mem_gb():
    """Peak RSS in GB (Linux ru_maxrss is in kilobytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024

mem_before = peak_mem_gb()

# ── Run method and time it ────────────────────────────────────────────────────
t0 = time.perf_counter()

sys_path_dir = os.path.dirname(__file__)
import sys
sys.path.insert(0, sys_path_dir)

if args.method == 'meld':
    from run_meld import get_cell_scores
    get_cell_scores(adata, X, CONDITION_KEY, SAMPLE_KEY,
                    {'knn': 30, 'beta': 67, 'n_jobs': 8})

elif args.method == 'daseq':
    from run_daseq import get_cell_scores
    get_cell_scores(adata, X, CONDITION_KEY, SAMPLE_KEY,
                    {'k_list': [10, 20, 30, 40, 50], 'n_jobs': 8})

elif args.method == 'milo':
    from run_milo import get_cell_scores
    get_cell_scores(adata, X, CONDITION_KEY, SAMPLE_KEY,
                    {'k': 30, 'prop': 0.1, 'n_jobs': 8})

elif args.method == 'multimil':
    from run_multimil import get_both_scores
    get_both_scores(adata, X, CONDITION_KEY, SAMPLE_KEY,
                    {'max_epochs': 200, 'learning_rate': 1e-4, 'batch_size': 256})

t1 = time.perf_counter()
wall_time = t1 - t0
peak_mem  = peak_mem_gb()

print(f"\n  wall_time = {wall_time:.1f}s  peak_mem = {peak_mem:.2f} GB", flush=True)

# ── Append to TSV ─────────────────────────────────────────────────────────────
row = {
    'method':       args.method,
    'n_cells':      adata.n_obs,
    'n_bags':       N_BAGS,
    'cells_per_bag': target_per_bag,
    'wall_time_s':  round(wall_time, 2),
    'peak_mem_gb':  round(peak_mem, 3),
    'seed':         args.seed,
}
new_df = pd.DataFrame([row])

if os.path.exists(OUT_TSV):
    existing = pd.read_csv(OUT_TSV, sep='\t')
    combined = pd.concat([existing, new_df], ignore_index=True)
else:
    combined = new_df

combined.to_csv(OUT_TSV, sep='\t', index=False)
print(f"  Appended to {OUT_TSV}", flush=True)
