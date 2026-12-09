"""
Compsim with within-type sub-population injection (Experiment B).

Extends generate_compsim.py: within CT01 (the most enriched cell type),
injects a "CT01-active" sub-population that is:
  - Transcriptionally distinct: offset by `sub_offset` units in dim 1 within CT01 space
  - Condition-preferential: active_frac_c2 of CT01 cells in C2, active_frac_c1 in C1

This lets us test whether methods can identify CT01-active within CT01 beyond
just identifying CT01 as compositionally enriched in C2.

Ground truth at cell-type level: CT01 is enriched (×enrichment_factor in C2).
Ground truth within CT01: is_ct01_active labels the disease-relevant sub-population.

Usage:
    python scripts/generate_compsim_subtype.py [--seed 0] [--sub_offset 2.0]
                                               [--active_frac_c2 0.30]
                                               [--active_frac_c1 0.05]
                                               [--outdir data/synthetic_v2]

Saves obs column 'is_ct01_active': True/False for CT01 cells, NaN for others.
File named: compsim_subtype_s{seed}_off{sub_offset}.h5ad
"""
import argparse
import os
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp

parser = argparse.ArgumentParser()
parser.add_argument('--seed',              type=int,   default=0)
parser.add_argument('--n_celltypes',       type=int,   default=12)
parser.add_argument('--n_samples',         type=int,   default=16)
parser.add_argument('--cells_per_sample',  type=int,   default=2000)
parser.add_argument('--n_dims',            type=int,   default=50)
parser.add_argument('--enrichment_factor', type=float, default=3.0)
parser.add_argument('--cluster_separation',type=float, default=2.5)
parser.add_argument('--dirichlet_concentration', type=float, default=10.0)
parser.add_argument('--batch_effect_std',  type=float, default=0.5)
parser.add_argument('--sub_offset',        type=float, default=2.0,
                    help='PCA offset of CT01-active vs CT01-resting within CT01 cluster. '
                         'Higher = more separable sub-type (default 2.0 = moderate overlap).')
parser.add_argument('--active_frac_c2',   type=float, default=0.30,
                    help='Fraction of CT01 cells that are "active" in C2 bags (default 0.30).')
parser.add_argument('--active_frac_c1',   type=float, default=0.05,
                    help='Fraction of CT01 cells that are "active" in C1 bags (default 0.05).')
parser.add_argument('--outdir',            default='data/synthetic_v2')
args = parser.parse_args()

rng   = np.random.default_rng(args.seed)
n_ct  = args.n_celltypes
n_smp = args.n_samples
cps   = args.cells_per_sample
n_d   = args.n_dims
ef    = args.enrichment_factor
sep   = args.cluster_separation
dconc = args.dirichlet_concentration
bs    = args.batch_effect_std

cluster_std = 1.0
spacing     = sep * cluster_std
grid        = np.arange(n_ct) * spacing
centers     = np.zeros((n_ct, n_d))
centers[:, 0] = grid
centers    += rng.normal(0, 0.5, size=(n_ct, n_d))

c1_props = np.ones(n_ct) / n_ct
n_enrich = n_ct // 3
n_deplet = n_ct // 3
c2_props = np.ones(n_ct, dtype=float)
c2_props[:n_enrich]                  *= ef
c2_props[n_enrich:n_enrich + n_deplet] /= ef
c2_props /= c2_props.sum()

gt_lfc = np.log2(c2_props / c1_props)

print(f'Seed={args.seed} | {n_ct} CTs | {n_smp} samples/cond | {cps} cells/sample')
print(f'FC={ef} | sep={sep}σ | dc={dconc} | bs={bs}')
print(f'Sub-type: CT01-active offset={args.sub_offset}, '
      f'frac C2={args.active_frac_c2}, frac C1={args.active_frac_c1}')

Xs, obs_rows = [], []

for cond, props in [('C1', c1_props), ('C2', c2_props)]:
    active_frac = args.active_frac_c2 if cond == 'C2' else args.active_frac_c1

    for s in range(n_smp):
        sid = f'{cond}_S{s + 1:02d}'
        sample_shift  = rng.normal(0, bs, size=n_d) if bs > 0 else np.zeros(n_d)
        sample_props  = rng.dirichlet(props * dconc)
        counts        = rng.multinomial(cps, sample_props)

        for ct_idx, n in enumerate(counts):
            if n == 0:
                continue
            ct_label   = f'CT{ct_idx + 1:02d}'
            center     = centers[ct_idx] + sample_shift
            is_ct01    = (ct_idx == 0)

            if is_ct01:
                # Split into active / resting sub-populations
                n_active  = int(round(n * active_frac))
                n_resting = n - n_active

                # CT01-resting: standard cluster
                if n_resting > 0:
                    Xr = rng.normal(center, cluster_std, size=(n_resting, n_d)).astype('float32')
                    Xs.append(Xr)
                    obs_rows.extend([
                        {'sample': sid, 'condition': cond, 'cell_type': ct_label,
                         'is_ct01_active': 'resting'}
                    ] * n_resting)

                # CT01-active: offset in dim 1 within cluster
                if n_active > 0:
                    center_active = center.copy()
                    center_active[1] += args.sub_offset  # offset within CT01 space
                    Xa = rng.normal(center_active, cluster_std,
                                    size=(n_active, n_d)).astype('float32')
                    Xs.append(Xa)
                    obs_rows.extend([
                        {'sample': sid, 'condition': cond, 'cell_type': ct_label,
                         'is_ct01_active': 'active'}
                    ] * n_active)
            else:
                Xct = rng.normal(center, cluster_std, size=(n, n_d)).astype('float32')
                Xs.append(Xct)
                obs_rows.extend([
                    {'sample': sid, 'condition': cond, 'cell_type': ct_label,
                     'is_ct01_active': 'other'}
                ] * n)

X_full = np.vstack(Xs)
obs    = pd.DataFrame(obs_rows)
obs.index = [f'cell_{i}' for i in range(len(obs))]

n_act_c2 = obs[(obs['condition'] == 'C2') & (obs['cell_type'] == 'CT01') &
               (obs['is_ct01_active'] == 'active')].shape[0]
n_ct01_c2 = obs[(obs['condition'] == 'C2') & (obs['cell_type'] == 'CT01')].shape[0]
n_act_c1 = obs[(obs['condition'] == 'C1') & (obs['cell_type'] == 'CT01') &
               (obs['is_ct01_active'] == 'active')].shape[0]
n_ct01_c1 = obs[(obs['condition'] == 'C1') & (obs['cell_type'] == 'CT01')].shape[0]
print(f'CT01-active: C2 {n_act_c2}/{n_ct01_c2} ({n_act_c2/max(n_ct01_c2,1):.2f}), '
      f'C1 {n_act_c1}/{n_ct01_c1} ({n_act_c1/max(n_ct01_c1,1):.2f})')

adata = ad.AnnData(
    X    = sp.csr_matrix(np.zeros((len(obs), 1), dtype='float32')),
    obs  = obs,
    obsm = {'X_pca': X_full},
    uns  = {'gt_lfc': {f'CT{i + 1:02d}': float(gt_lfc[i]) for i in range(n_ct)},
            'sub_offset': args.sub_offset,
            'active_frac_c2': args.active_frac_c2,
            'active_frac_c1': args.active_frac_c1},
)

os.makedirs(args.outdir, exist_ok=True)
outpath = os.path.join(
    args.outdir,
    f'compsim_subtype_s{args.seed}_off{args.sub_offset:.1f}.h5ad',
)
adata.write_h5ad(outpath)
print(f'\nSaved {len(adata)} cells → {outpath}')
print(f'Samples: {obs["sample"].nunique()} | '
      f'CT01-active overall: {(obs["is_ct01_active"] == "active").sum()} cells')
