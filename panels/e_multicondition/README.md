# Supp. Fig. 3e — Multi-condition recovery, Stephenson COVID PBMC (healthy / mild / severe)

* **DA methods and MultiMIL attention:** `../../scripts/multicond_trial.py
  --method {meld,daseq,milo,multimil}`, launcher
  `SuppFig3e_multicondition_DA_and_attention__run_multicond_trial.sh`
  → `data/ct_trial_multicond/{mild,severe}_vs_healthy/*.tsv`. DA methods are run as separate pairwise
  analyses; MultiMIL uses the single Step-1 PBMC model.
* **MultiMIL bag-classifier score:** `../../scripts/multicond_bagprob.py`, run interactively with
  default arguments → `data/ct_trial_multicond/bagprob_summary.tsv`, `*/multimil_bagprob.tsv`. From
  the repository root:
  ```bash
  python scripts/multicond_bagprob.py
  ```

Summary table: `../summary_tables/`.
