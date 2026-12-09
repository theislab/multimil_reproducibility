"""
NEW SCRIPT — written for the code release (not part of the original analysis runs).

The Supp. Fig. 3 plotting notebook reads several summary tables that were
written interactively and are not produced by any script in this repository.
This script rebuilds them from the raw per-run result files, using the
aggregation rules that reproduce the existing tables.

It writes ONLY to --outdir (default: data/regenerated_summaries/) and never
overwrites the original result files.

Panel  Output file                              Original file it reproduces
-----  ---------------------------------------  -----------------------------------------------
(a)    within_type_summary_hlca_attn_signed.tsv data/within_type/summary_hlca_attn_signed.tsv
(e)    multicondition_summary.tsv               data/multicondition/summary.tsv
(f)    real_dataset_summary_4datasets.tsv       rows of data/real_dataset_summary.tsv for the
                                                Wilk / HLCA / Stephenson datasets (values; the
                                                Stephenson label is corrected to 39 bags), plus the
                                                BCR-XL markers24 rows computed as in the plotting
                                                notebook (mean / population SD over boot0-2 only)
(g)    subtype_auroc_summary.tsv                data/subtype_auroc/summary.tsv  (30 % abundance)
(g)    subtype_auroc_frac0.10_summary.tsv       10 % abundance (offset 2.0) mean / SD over seeds
(g)    subtype_auroc_frac0.50_summary.tsv       50 % abundance (offset 2.0) mean / SD over seeds

Missing per-run result files raise an error rather than being skipped.

Usage (from da_benchmark/):
    python panels/summary_tables/NEW_aggregate_SuppFig3_summary_tables.py [--bench_dir DIR] [--outdir DIR]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

p = argparse.ArgumentParser()
p.add_argument('--bench_dir',
               default='/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark')
p.add_argument('--outdir', default='data/regenerated_summaries')
args = p.parse_args()
os.chdir(args.bench_dir)
os.makedirs(args.outdir, exist_ok=True)


def out(name):
    return os.path.join(args.outdir, name)


# ── (a) within-type resolution, HLCA ──────────────────────────────────────────
# Mean over Leiden seeds {42, 0, 1} at resolution 1.0, rounded to 3 decimals.
# DA methods use metric 'score'; MultiMIL uses metric 'attn_signed' (-> mm_attn).
WT_SEEDS = [42, 0, 1]
WT_METHODS = [('meld', 'score', 'meld'), ('daseq', 'score', 'daseq'),
              ('milo', 'score', 'milo'), ('multimil', 'attn_signed', 'mm_attn')]
frames = []
for m, metric, label in WT_METHODS:
    for s in WT_SEEDS:
        df = pd.read_csv(f'data/within_type/{m}_hlca_s{s}_lr1.0_within_r.tsv', sep='\t')
        df = df[df['metric'] == metric][['cell_type', 'spearman_r']].copy()
        df['method'] = label
        df['seed'] = s
        frames.append(df)
wt = pd.concat(frames)
ct_order = list(dict.fromkeys(
    pd.read_csv('data/within_type/meld_hlca_s42_lr1.0_within_r.tsv', sep='\t')['cell_type']))
rows = []
for ct in ct_order:
    for _, _, label in WT_METHODS:
        sel = wt[(wt['cell_type'] == ct) & (wt['method'] == label)]
        assert len(sel) == len(WT_SEEDS), (ct, label, len(sel))
        rows.append({'cell_type': ct, 'method': label,
                     'r': round(float(sel['spearman_r'].mean()), 3)})
pd.DataFrame(rows).to_csv(out('within_type_summary_hlca_attn_signed.tsv'), sep='\t', index=False)


# ── helpers for ct_trial-style outputs (cell_type, gt_lfc, score columns) ────
def spearman_from_file(path):
    """{score_col: Spearman r vs gt_lfc}; same rule as scripts/real_dataset_summary.py."""
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, sep='\t', index_col='cell_type')
    gt = df['gt_lfc']
    res = {}
    for col in df.columns:
        if col == 'gt_lfc':
            continue
        r, _ = spearmanr(gt, df[col])
        res[col] = float(r)
    return res


# ── (e) multi-condition (Stephenson COVID PBMC, healthy / mild / severe) ─────
# Spearman r of DA scores / MultiMIL attention vs ground-truth LFC, rounded to 4.
# (The MultiMIL bag-classifier rows are written by scripts/multicond_bagprob.py
#  to data/ct_trial_multicond/bagprob_summary.tsv.)
rows = []
for cmp in ['mild_vs_healthy', 'severe_vs_healthy']:
    for m in ['meld', 'daseq', 'milo']:
        r = spearman_from_file(f'data/ct_trial_multicond/{cmp}/{m}.tsv')[m]
        rows.append({'comparison': cmp, 'method': m, 'r': round(r, 4)})
    r = spearman_from_file(f'data/ct_trial_multicond/{cmp}/multimil.tsv')['multimil_attn']
    rows.append({'comparison': cmp, 'method': 'mm_attn', 'r': round(r, 4)})
pd.DataFrame(rows).to_csv(out('multicondition_summary.tsv'), sep='\t', index=False)


# ── (f) cell-type composition recovery, four datasets ────────────────────────
# Wilk / HLCA / Stephenson: same replicate rule as scripts/real_dataset_summary.py
#   DA methods : main run + boot0..2            (n = 4), SD with ddof=1
#   MultiMIL   : main run (+ seed1, seed2 for covid_pbmc, freshly trained), ddof=1
# BCR-XL (markers-only, 24 channels): as in the plotting notebook,
#   mean and population SD (ddof=0) over boot0..2 only.
# Note: the "bootstrap" replicates of scripts/cell_type_trial.py drop one sample
# per condition (leave-one-out subsampling), and are not applied to MultiMIL.
REAL = [  # (result dir, dataset label, extra MultiMIL training seeds)
    ('data/ct_trial',           'COVID PBMC\n(14 bags)',      [1, 2]),  # Wilk et al. 2020
    ('data/ct_trial_hlca',      'HLCA IPF\n(134 bags)',       []),      # Sikkema et al. 2023
    ('data/ct_trial_pbmc_wilk', 'Stephenson PBMC\n(39 bags)', []),      # Stephenson et al. 2021
]                                                                       # (key 'pbmc_wilk' is historical)

COL2LAB = {'meld': 'meld', 'daseq': 'daseq', 'milo': 'milo',
           'multimil_attn': 'mm_attn', 'multimil_bagprob': 'mm_bagprob'}
rows = []
for d, label, mm_seeds in REAL:
    reps = {k: [] for k in COL2LAB}
    for m in ['meld', 'daseq', 'milo']:
        for path in [f'{d}/{m}.tsv'] + [f'{d}/boot{b}/{m}.tsv' for b in range(3)]:
            reps[m].append(spearman_from_file(path)[m])          # KeyError if a run is missing
    for path in [f'{d}/multimil.tsv'] + [f'{d}/seed{s}/multimil.tsv' for s in mm_seeds]:
        sc = spearman_from_file(path)
        for c in ['multimil_attn', 'multimil_bagprob']:
            reps[c].append(sc[c])
    for c, lab in COL2LAB.items():
        v = reps[c]
        assert len(v) == (4 if c in ('meld', 'daseq', 'milo') else 1 + len(mm_seeds)), (d, c, len(v))
        rows.append({'dataset': label, 'method': lab, 'r_mean': float(np.mean(v)),
                     'r_sd': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 'n': len(v)})

d = 'data/ct_trial_bcr_xl_markers24'
reps = {k: [] for k in COL2LAB}
for b in range(3):
    for m in ['meld', 'daseq', 'milo', 'multimil']:
        for c, r in spearman_from_file(f'{d}/boot{b}/{m}.tsv').items():
            reps[c].append(r)
for c, lab in COL2LAB.items():
    v = reps[c]
    assert len(v) == 3, (d, c, len(v))
    rows.append({'dataset': 'BCR-XL markers24\n(16 bags)', 'method': lab,
                 'r_mean': float(np.mean(v)), 'r_sd': float(np.std(v, ddof=0)), 'n': len(v)})
pd.DataFrame(rows).to_csv(out('real_dataset_summary_4datasets.tsv'), sep='\t', index=False)


# ── (g) synthetic sub-type detection ─────────────────────────────────────────
# Duplicate rows (same data_path, method, seed) are dropped keeping the FIRST
# occurrence; then mean and sample SD (ddof=1) over seeds. Duplicates arise because
# (i) the CPU and GPU jobs of run_subtype_compsim.sh both scored the methods, and
# (ii) run_wrap_up.sh (not included) re-ran frac 0.10 seeds 1-2 and appended rows.
# Keeping the first uses the CPU-job rows (i) and the section-E rows of
# run_reviewer_analyses.sh (ii).
def subtype_summary(results_path, outname):
    df = pd.read_csv(results_path, sep='\t')
    df = df.drop_duplicates(subset=['data_path', 'method', 'seed'], keep='first')
    df['method'] = df['method'].replace({'multimil_attn': 'mm_attn',
                                         'multimil_bagprob': 'mm_bagprob'})
    g = (df.groupby(['sub_offset', 'method'])['within_ct01_auroc']
           .agg(auroc_mean='mean', auroc_sd='std', n='count').reset_index()
           .rename(columns={'sub_offset': 'offset'}))
    g['auroc_mean'] = g['auroc_mean'].round(4)
    g['auroc_sd'] = g['auroc_sd'].round(4)
    g.to_csv(out(outname), sep='\t', index=False)


subtype_summary('data/subtype_auroc/results.tsv', 'subtype_auroc_summary.tsv')
subtype_summary('data/subtype_auroc_frac0.10/results.tsv', 'subtype_auroc_frac0.10_summary.tsv')
subtype_summary('data/subtype_auroc_frac0.50/results.tsv', 'subtype_auroc_frac0.50_summary.tsv')

print('wrote:', sorted(os.listdir(args.outdir)))
