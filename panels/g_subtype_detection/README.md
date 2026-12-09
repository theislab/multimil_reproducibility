# Supp. Fig. 3g — Synthetic sub-population detection

* **Data:** `../../scripts/generate_compsim_subtype.py --seed S --sub_offset O [--active_frac_c2 F] --outdir ...`
* **Scoring:** `../../scripts/subtype_auroc.py --data_path ... --seed S --outdir ...`. It computes the
  within-cell-type AUROC for the injected sub-population, for MELD, DA-seq, Milo, MultiMIL attention
  and the MultiMIL bag-classifier score.

Runs used:

* **Separability sweep (abundance 30 %):**
  * offsets 0.5, 1.0, 2.0 and 4.0 × seeds 0–2: launcher
    `SuppFig3g_subtype_separability_sweep__run_subtype_compsim.sh` → `data/synthetic_v2/`,
    `data/subtype_auroc/results.tsv`. (The launcher's header says three offsets; it runs four.)
  * offset 0.0: ad-hoc, from the repository root:
    ```bash
    for S in 0 1 2; do python scripts/generate_compsim_subtype.py --seed $S --sub_offset 0.0 --outdir data/synthetic_v2; done
    for S in 0 1 2; do python scripts/subtype_auroc.py --data_path data/synthetic_v2/compsim_subtype_s${S}_off0.0.h5ad --seed $S; done
    ```
* **Abundance 10 % and 50 % at offset 2.0:** launcher
  `SuppFig3g_subtype_abundance_10-50pct__run_reviewer_analyses.sh`, **section E only**
  (`--active_frac_c2 {0.10,0.50}` → `data/synthetic_v2_frac{F}/`, `data/subtype_auroc_frac{F}/results.tsv`).
  The other sections of this launcher belong to analyses that are not part of the revision; their
  scripts are not included.

The `results.tsv` files contain duplicate rows. The summary script removes them, keeping the first:
* In the separability sweep, the CPU and GPU jobs of `run_subtype_compsim.sh` both scored the methods.
  Keeping the first uses the CPU-job rows.
* For 10 % abundance, a later job (`run_wrap_up.sh`, not included) re-ran seeds 1–2 and appended rows.
  Keeping the first uses the section-E rows.

Summary tables: `../summary_tables/`.
