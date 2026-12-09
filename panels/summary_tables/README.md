# Summary tables read by the Supp. Fig. 3 plotting notebook

`NEW_aggregate_SuppFig3_summary_tables.py` was written for this release. No script wrote the summary
tables that the plotting notebook reads, so this one rebuilds them from the per-run result files of
panels a, e, f and g. From the repository root:

```bash
python panels/summary_tables/NEW_aggregate_SuppFig3_summary_tables.py --outdir data/regenerated_summaries
```

`--outdir` is resolved relative to `--bench_dir`, which defaults to the original `da_benchmark/` folder.
So the default writes a new folder `data/regenerated_summaries/` there. Pass an absolute `--outdir` to
write elsewhere. No existing file is overwritten.

Aggregation rules:
* (a) mean over Leiden seeds 42, 0 and 1, rounded to 3 decimals;
* (e) Spearman r rounded to 4 decimals;
* (f) mean ± SD over the main run and the bootstrap / seed replicates. For BCR-XL markers24 it uses the
  mean and population SD over bootstrap runs 0–2 only;
* (g) mean ± SD over three seeds, after dropping duplicate (data, method, seed) rows and keeping the
  first.

The output was checked against the original tables:
* `within_type/summary_hlca_attn_signed.tsv` and `subtype_auroc/summary.tsv`: byte-identical.
* `multicondition/summary.tsv`: identical values.
* `real_dataset_summary.tsv`, Wilk / HLCA / Stephenson rows: identical values (15/15). The Stephenson
  label is corrected from "38 bags" to "39 bags" (13 donors per condition).

A missing per-run result file raises an error rather than being skipped.
