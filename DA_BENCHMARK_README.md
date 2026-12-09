# MultiMIL revision — code for the differential-abundance benchmark (Supplementary Figure 3)

This folder holds the code used for the new differential-abundance (DA) benchmark in the revised manuscript *"Weakly supervised learning uncovers phenotypic signatures in single-cell data"*. The benchmark compares MultiMIL with Milo, DA-seq and MELD, and appears as Supplementary Figure 3 (Reviewer 1, Comments 1–2; Reviewer 2, Comment 1).

All files are **verbatim copies** of the scripts that produced the results, with two exceptions:
* **Launcher shell scripts.** They were renamed with a panel prefix; the original file name is kept
  after the double underscore (`__`). The SLURM `--mail-user` address was also removed; no other line
  was changed.
* **`panels/summary_tables/NEW_aggregate_SuppFig3_summary_tables.py`.** It was written for
  this release (see Step 4).

The other revision analyses are released separately as notebooks:
- the label-permutation negative control (R1 C4)
- the Salcher et al. NSCLC validation of the 16-gene signature (R1 C5)
- the macrophage reclustering / attention-octile / within-cluster analysis (Figure 5; R2 C2)
- the monocyte pseudobulk DESeq2 analysis (Supp. Fig. 6; R2 C3)
- the plotting notebook for Supp. Fig. 3

The MultiMIL package itself is available at https://github.com/theislab/multimil.

---

## Folder layout

```
(repository root)                    everything for Supp. Fig. 3
├── DA_BENCHMARK_README.md           this file: overview, environment, inputs, steps 1–4
├── step1_multimil_model_training/   STEP 1 – train the MultiMIL models whose attention / checkpoints
│   │                                the benchmark loads (HLCA IPF; Stephenson COVID PBMC)
│   │                                [original location: data/multiMIL/multiMIL_benchmark/]
│   ├── Snakefile, config.yaml, config_hlca.yaml, config_pbmc.yaml, envs/benchmark.yaml
│   ├── params/{hlca_healthy_ipf,pbmc_covid_3cond}/*.tsv   hyper-parameter grids
│   ├── scripts/                     run_method.py, run_multimil.py, utils.py, find_best.py,
│   │                                save_anndata.py (+ baseline modules imported by run_method.py)
│   ├── 1a_train_multimil_HLCA__run_hlca.sh
│   ├── 1b_train_multimil_PBMC__run_pbmc.sh
│   └── 1c_select_best_and_save_attention__run_save_anndata.sh
├── Snakefile, config.yaml           STEP 2 – real-data preparation (only rule `preprocess_real`)
├── envs/py.yaml, envs/r.yaml
├── scripts/                         all analysis scripts (.py / .R), shared by the panels
│                                    [original location: data/multiMIL/da_benchmark/scripts/]
└── panels/                          STEP 3–4 – one folder per figure panel, each with a README
    ├── a_within_type_resolution/        that names its scripts, launchers and ad-hoc commands
    ├── b_macrophage_profibrotic/
    ├── cd_runtime_memory_scaling/
    ├── e_multicondition/
    ├── f_composition_recovery/
    ├── g_subtype_detection/
    └── summary_tables/              STEP 4 – rebuilds the summary tables the plotting notebook reads
```

The code uses the absolute paths of the original locations. In particular, the benchmark scripts read
the Step-1 outputs from `.../data/multiMIL/multiMIL_benchmark/data/multimil/...`.

The launchers (`SuppFig3<panel>_<what>__<original_name>.sh` in the panel folders) can be started from
anywhere. Each one `cd`s into the original absolute directory (`BENCHMARK_DIR` / `BENCH` at the top of
the file) and calls `scripts/...` relative to it. To rerun elsewhere, change that variable, the Python
interpreter path (`PYTHON=...`), the conda environment name, and the SLURM partition / QOS / mail
settings. Commands in the READMEs are run from the repository root.

The scripts in `scripts/` import each other (`run_meld`, `run_daseq`, `run_milo` →
`milo_standalone`, `run_multimil`, `utils`), so they stay together in one folder rather than being
split across the panel folders.

## Environment

* `envs/py.yaml` — Python environment `da_benchmark_py`, used for all DA-benchmark jobs.
  The yaml does not pin versions. The installed environment that produced the results has:
  Python 3.10.20, multimil 0.3.2, scvi-tools 0.20.3, torch 2.4.1+cu118, pertpy 0.10.0,
  pydeseq2 0.5.1, meld 1.0.2, graphtools 2.1.0, scanpy 1.11.5, anndata 0.10.9, numpy 1.26.4,
  pandas 2.0.3, scipy 1.15.2, scikit-learn 1.7.2, snakemake 7.32.4.
  The environment's `lib/` must be on `LD_LIBRARY_PATH`, otherwise SciPy fails to import
  (`GLIBCXX_3.4.30 not found`). Every launcher sets this with
  `export LD_LIBRARY_PATH=$ENV/lib:$LD_LIBRARY_PATH`.
* `envs/r.yaml` — R environment `da_benchmark_r`, used only by `preprocess_real.R`.
  The script also needs the Bioconductor package **HDCytoData** (`bioconductor-hdcytodata`). It is
  installed in the environment that was used but is not listed in `r.yaml`.
* `step1_multimil_model_training/envs/benchmark.yaml` — environment `multimil_benchmark` for Step 1. The Snakemake
  rules ran with this environment activated, without `--use-conda`. The environment still exists
  at `/lustre/groups/ml01/workspace/julia.beckmann/envs/multimil_benchmark`. Its conda history shows
  it was created from `benchmark.yaml` on 2026-03-23, but the pip-installed packages were re-installed
  on 2026-04-22, after the Step-1 models were trained. It now has Python 3.10.20, multimil 0.3.2,
  scvi-tools 0.20.3, torch 2.10.0 and pertpy 0.9.5. The versions used for training are not recorded.
* DA-seq is the Python k-NN re-implementation in `scripts/run_daseq.py`; Milo is run via
  `scripts/milo_standalone.py` (pertpy / PyDESeq2). No R is needed for the DA methods.
* The scripts hard-code `n_jobs=8`. Run them with at least 8 CPUs (as the launchers request). With
  fewer CPUs, neighbour graphs on more than 4,096 cells fail in numba
  (`The number of threads must be between 1 and N`); `export NUMBA_NUM_THREADS=8` avoids this.

## External input data (not included)

| Used for | Path referenced in the code |
|---|---|
| HLCA IPF vs healthy, 30-d scANVI embedding (450,214 cells, 134 samples; carries CV columns `split0..4`) | `/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya/multimil_reproducibility/pipeline_mil/data/pp/hlca_healthy_ipf_embed_balanced_final.h5ad` |
| HLCA full gene expression (macrophage SPP1 / profibrotic genes, panel b) | `/lustre/groups/ml01/projects/2022_multigrate_anastasia.litinetskaya/multimil_reproducibility/pipeline_mil/data/raw/HLCA_full_v1.1_to_share.h5ad` |
| Stephenson et al. 2021 COVID PBMC, scVI latent (healthy / mild / severe, 13 donors each) | `/lustre/groups/ml01/workspace/anastasia.litinetskaya/code/multimil_reproducibility/pbmc/data/scvi_latent_3_cond_balanced.h5ad` |
| Wilk et al. 2020 COVID PBMC | `/lustre/groups/ml01/workspace/julia.beckmann/data/multiMIL/da_benchmark/data/raw/covid_pbmc_raw.h5ad` (from covid19cellatlas.org `wilk20_processed.h5ad`, GSE150728; see header of `preprocess_real.R`) |
| Bodenmiller et al. 2012 BCR-XL CyTOF | downloaded inside `preprocess_real.R` via `HDCytoData::Bodenmiller_BCR_XL_SE()` |

---

## Step 1 — MultiMIL models used by the benchmark (`step1_multimil_model_training/`)

The DA benchmark reads the outputs of two trained models. `find_best.py` chose each one as the
setting with the best mean CV accuracy:

| Dataset | Output used downstream | Parameter row (1-based data row) | Key settings |
|---|---|---|---|
| HLCA IPF vs healthy | `data/multimil/hlca_healthy_ipf/52db3ba748/` (checkpoints) and `52db3ba748_adata_both.h5ad` (`cell_attn`) | `params/hlca_healthy_ipf/multimil.tsv`, row 3 | gated attention, lr 1e-4, batch 256, 5 CV splits |
| Stephenson COVID PBMC | `data/multimil/pbmc_covid_3cond/02e6ed8218/` and `02e6ed8218_adata_both.h5ad` | `params/pbmc_covid_3cond/multimil.tsv`, row 2 | gated attention, lr 1e-3, batch 256, 5 CV splits |

The folder name (hash) is computed from the parameter row by `scripts/utils.create_hash`.

Which outputs each panel uses:

* **HLCA model** — attention in panels a and b, and both attention and the bag-classifier score in the
  HLCA row of panel f.
* **Stephenson model** — attention and the bag-classifier score in panel e.
* **Stephenson row of panel f** — `cell_type_trial.py --dataset pbmc_wilk` trains a new MultiMIL model.
  From Step 1 it uses only the latent space stored in `02e6ed8218_adata_both.h5ad`.

1. `1a_train_multimil_HLCA__run_hlca.sh`, `1b_train_multimil_PBMC__run_pbmc.sh` run
   `snakemake --until run_method`, i.e. `scripts/run_method.py` → `scripts/run_multimil.py`.
2. `1c_select_best_and_save_attention__run_save_anndata.sh` runs the remaining rules: `merge` (inline
   in the Snakefile) → `scripts/find_best.py` → `scripts/save_anndata.py`. The last one reloads the
   best-epoch checkpoint of each split, computes per-cell attention, and writes `*_adata_both.h5ad`.

`run_method.py` imports every baseline module at start-up (`pb_*`, `gex_*`, `ct_pb_*`, `freq_*`,
`run_milo`, `run_meld`, `run_daseq`). `best.tsv` is built from every method listed in `config.yaml`.
These modules and their parameter files are therefore included, even though only the `multimil` rows
feed the DA benchmark.

Further notes on rerunning Step 1:

* The Snakefile reads `config.yaml` because the file name is hard-coded (`configfile:`). The
  `--configfile config_{hlca,pbmc}.yaml` passed by the launchers does not restrict the task list.
* Parsing the Snakefile writes `data/tasks.tsv`, so create `data/` before the first run.
* Always run with explicit targets, as the launchers do. The default `rule all` includes
  `plot_accuracy`, whose script is not part of this release.
* In the original run, `merge` and `find_best` (`data/reports/methods.tsv`, `best.tsv`) were executed
  before `run_save_anndata.sh`, in a separate Snakemake call that has no log. On a fresh run,
  `run_save_anndata.sh` builds them automatically as dependencies.

## Step 2 — Real-data preparation (repository root)

```bash
snakemake --snakefile Snakefile --until preprocess_real --cores 4 --use-conda --rerun-incomplete --nolock
#  -> scripts/preprocess_real.R  ->  data/real/covid_pbmc.h5ad (Wilk; 44,721 cells, 14 samples)
#                                     data/real/bcr_xl.h5ad    (Bodenmiller; 172,791 cells, 16 samples)
#                                     (+ human_pancreas.h5ad, levine32.h5ad — not used in Supp. Fig. 3)
python scripts/make_bcr_xl_markers_only.py
#  -> data/real/bcr_xl_markers24.h5ad  (24 marker channels only; the sample-barcode channels are removed)
```

This Snakemake call is step 1 of the original `run_benchmark.sh`. The remaining steps of that
launcher belong to an earlier benchmark design and are not part of this release.

Notes on rerunning:

* Only rule `preprocess_real` is used. The other rules in this Snakefile refer to scripts that are not
  included.
* Parsing the Snakefile writes `data/tasks.tsv`, so create `data/` first.

## Step 3 — Supplementary Figure 3, panel by panel

Each panel folder in `panels/` has its own README with the scripts, launchers and
ad-hoc commands (jobs submitted directly with `sbatch --wrap`, recovered from the SLURM records).

| Panel | Folder | Main script(s) in `scripts/` |
|---|---|---|
| a — within-cell-type resolution (HLCA) | `panels/a_within_type_resolution/` | `within_type_benchmark.py` |
| b — within-macrophage profibrotic detection (HLCA) | `panels/b_macrophage_profibrotic/` | `macrophage_profibrotic_auroc.py` |
| c, d — runtime and peak memory | `panels/cd_runtime_memory_scaling/` | `run_scaling_benchmark.py` |
| e — multi-condition recovery (Stephenson) | `panels/e_multicondition/` | `multicond_trial.py`, `multicond_bagprob.py` |
| f — cell-type composition recovery, 4 datasets | `panels/f_composition_recovery/` | `cell_type_trial.py` |
| g — synthetic sub-population detection | `panels/g_subtype_detection/` | `generate_compsim_subtype.py`, `subtype_auroc.py` |

Shared by all panels: `run_meld.py`, `run_daseq.py`, `run_milo.py` + `milo_standalone.py`,
`run_multimil.py`, `utils.py`.

## Step 4 — Summary tables read by the plotting notebook

See `panels/summary_tables/README.md`. From the repository root:

```bash
python panels/summary_tables/NEW_aggregate_SuppFig3_summary_tables.py --outdir data/regenerated_summaries
```
