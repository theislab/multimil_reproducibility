# Supp. Fig. 3a — Within-cell-type resolution, seven HLCA cell types

Script: `../../scripts/within_type_benchmark.py`. It builds Leiden sub-clusters per cell type and
computes the Spearman r between the per-subcluster mean score and the IPF fraction. The MultiMIL score
is signed attention (`attn_signed`), loaded from the Step-1 HLCA model.

Runs used: `--dataset hlca`, resolution 1.0 (default), Leiden seeds 42, 0 and 1, methods meld / daseq /
milo / multimil → `data/within_type/{method}_hlca_s{seed}_lr1.0_within_r.tsv`.

| Runs | How they were run |
|---|---|
| seed 42: meld, daseq, milo | launcher `SuppFig3a_within_type_HLCA__run_within_type_benchmark.sh` |
| seeds 0 and 1: milo | launcher `SuppFig3a_within_type_HLCA_milo_seeds0-1__run_expA_sweep.sh` (only the HLCA milo runs at resolution 1.0 of this sweep are used) |
| seeds 0 and 1: meld, daseq; seeds 42, 0, 1: multimil | ad-hoc, see below |

Ad-hoc commands, submitted with `sbatch --wrap` and recovered from the SLURM records. Run them from
the repository root:

```bash
python scripts/within_type_benchmark.py --method meld  --dataset hlca --leiden_seed 0
python scripts/within_type_benchmark.py --method meld  --dataset hlca --leiden_seed 1
python scripts/within_type_benchmark.py --method daseq --dataset hlca --leiden_seed 0
python scripts/within_type_benchmark.py --method daseq --dataset hlca --leiden_seed 1
for SEED in 42 0 1; do
  python scripts/within_type_benchmark.py --method multimil --dataset hlca --leiden_seed $SEED
done
```

Summary table (mean over the three seeds): `../summary_tables/`.
