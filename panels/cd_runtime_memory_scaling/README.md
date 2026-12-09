# Supp. Fig. 3c, d — Runtime and peak-memory scaling, HLCA subsets of 10³–10⁶ cells

Script: `../../scripts/run_scaling_benchmark.py --method {meld,daseq,milo,multimil} --n_cells N --seed 0
--outfile data/scaling_results_hlca_2.tsv` for N ∈ {1e3, 5e3, 1e4, 5e4, 1e5, 2.5e5, 5e5, 1e6}.

Launcher: `SuppFig3cd_runtime_memory_scaling__run_replication.sh`, **sections 1a/1b only**. Section 2
of this launcher re-ran the 35-channel BCR-XL data and is not used in the figure.

Notes:
* Each subset has 8 bags. The timed region includes importing the method's packages.
* At N = 1,000 (125 cells per bag), MultiMIL's bags are smaller than its batch size of 256. The
  training loop therefore runs 0 steps; the original log shows `Training: 0/200`.
