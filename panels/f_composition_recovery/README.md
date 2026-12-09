# Supp. Fig. 3f — Cell-type composition recovery, four datasets

Script for all datasets: `../../scripts/cell_type_trial.py`. It correlates the per-cell-type mean score
with the ground-truth composition log-fold-change.

| Dataset | `--dataset` key | Output folder |
|---|---|---|
| Wilk et al. 2020 | `covid_pbmc` | `data/ct_trial/` |
| Sikkema et al. 2023 (HLCA) | `hlca` | `data/ct_trial_hlca/` |
| **Stephenson et al. 2021** (the key name is historical) | `pbmc_wilk` | `data/ct_trial_pbmc_wilk/` |
| Bodenmiller et al. 2012 | `bcr_xl` + `--data_path data/real/bcr_xl_markers24.h5ad` | `data/ct_trial_bcr_xl_markers24/` |

| Dataset | Main run | Replicates |
|---|---|---|
| Wilk | DA methods: launcher `SuppFig3f_Wilk_COVID_DA_methods__run_covid_trial.sh` (*). MultiMIL: ad-hoc `python scripts/cell_type_trial.py --method multimil --dataset covid_pbmc` | launcher `SuppFig3f_bootstrap_and_seed_replicates__run_real_bootstrap.sh` (DA bootstrap 0–2; MultiMIL training seeds 1, 2) |
| HLCA | DA methods: launcher `SuppFig3f_HLCA_DA_methods__run_hlca_trial.sh`. MultiMIL (pre-trained Step-1 model): ad-hoc `python scripts/cell_type_trial.py --method multimil --dataset hlca` | `...run_real_bootstrap.sh` (DA bootstrap 0–2) |
| Stephenson | ad-hoc: `python scripts/cell_type_trial.py --method {meld,daseq,milo,multimil} --dataset pbmc_wilk` | `...run_real_bootstrap.sh` (DA bootstrap 0–2) |
| BCR-XL markers24 | launcher `SuppFig3f_BCR-XL_markers24__run_bcr_xl_markers24.sh` | launcher `SuppFig3f_BCR-XL_markers24_bootstrap__run_bcr_xl_markers24_bootstrap.sh` (bootstrap 0–2) |

Ad-hoc commands were submitted with `sbatch --wrap` (recovered from the SLURM records). Run them from
the repository root.

(*) `run_covid_trial.sh` calls `cell_type_trial.py` without `--dataset`, but the current version of
`cell_type_trial.py` requires it. Add `--dataset covid_pbmc` to rerun.

How the replicates work:

* **"Bootstrap" (`--bootstrap_seed B`).** `cell_type_trial.py` drops one randomly chosen sample per
  condition (leave-one-sample-out subsampling, without replacement). The header comment of
  `run_real_bootstrap.sh` and the `--bootstrap_seed` help text say "with replacement", which is wrong.
* **MultiMIL.** The bootstrap subsampling is not applied to MultiMIL. Its replicates are extra training
  seeds instead (Wilk only, `seed1/`, `seed2/`). The three BCR-XL markers24 "bootstrap" MultiMIL runs
  therefore retrain on identical data and give identical results.

`run_real_bootstrap.sh` also loops over `bcr_xl` (35 channels) and `levine32`; neither is used in
Supp. Fig. 3.

Summary table: `../summary_tables/`.
