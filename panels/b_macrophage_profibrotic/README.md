# Supp. Fig. 3b — Within-macrophage profibrotic detection, HLCA IPF

Script: `../../scripts/macrophage_profibrotic_auroc.py`. It covers 158,750 macrophages and computes the
AUROC of MELD, DA-seq and MultiMIL attention against two separate ground truths:
* SPP1 > median
* a profibrotic composite (SPP1, TREM2, GPNMB, LGMN) > 75th percentile

Output: `data/macrophage_profibrotic/results.tsv`.

There is no launcher. The script was run once as an ad-hoc job (CPU, 160 GB), from the repository root:

```bash
python scripts/macrophage_profibrotic_auroc.py
```
