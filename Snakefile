import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(workflow.basedir, "scripts"))
from utils import create_tasks_df

configfile: "config.yaml"

BENCHMARK_DIR = os.path.dirname(workflow.snakefile)

# Results directory — override with: snakemake --config results_dir=data/results_v2
RESULTS_DIR = config.get("results_dir", "data/results")

# Pre-compute all task combinations
tasks_df = create_tasks_df("config.yaml", save="data/tasks.tsv")
HASHES = tasks_df["hash"].tolist()

# Methods split by language for different conda envs
PY_METHODS = [m for m, v in config["METHODS"].items() if v["lang"] == "python"]
R_METHODS  = [m for m, v in config["METHODS"].items() if v["lang"] == "r"]


# ── Synthetic data generation ─────────────────────────────────────────────────

ENV_PY = "da_benchmark_py"
ENV_R  = "da_benchmark_r"

rule generate_synthetic:
    output:
        linear  = "data/synthetic/linear.h5ad",
        branch  = "data/synthetic/branch.h5ad",
        cluster = "data/synthetic/cluster.h5ad",
    conda: ENV_R
    script: "scripts/generate_synthetic.R"


# ── Real data preprocessing ───────────────────────────────────────────────────

rule preprocess_real:
    output:
        covid    = "data/real/covid_pbmc.h5ad",
        pancreas = "data/real/human_pancreas.h5ad",
        bcr_xl   = "data/real/bcr_xl.h5ad",
        levine32 = "data/real/levine32.h5ad",
    conda: ENV_R
    script: "scripts/preprocess_real.R"


# ── Per-method evaluation (Python methods) ───────────────────────────────────

rule run_method_py:
    input:
        dataset = lambda wc: tasks_df.loc[tasks_df["hash"] == wc.hash, "dataset_path"].iloc[0],
    output:
        tsv    = os.path.join(RESULTS_DIR, "{hash}", "auroc.tsv"),
        scores = os.path.join(RESULTS_DIR, "{hash}", "scores.npz"),
    params:
        task = lambda wc: tasks_df.loc[tasks_df["hash"] == wc.hash].iloc[0].to_dict(),
    resources:
        # multiMIL uses GPU; all others are CPU-only. Cap GPU jobs at 1 so they
        # don't fight over device memory while CPU tasks fill the remaining slots.
        gpu = lambda wc: 1 if tasks_df.loc[tasks_df["hash"] == wc.hash, "method"].iloc[0] == "multimil" else 0,
        # Large datasets need ~100GB RAM; cap total at 160GB so two heavy tasks
        # never run simultaneously (100+100=200 > 160), but heavy+light is fine.
        mem_mb = lambda wc: 100000 if tasks_df.loc[tasks_df["hash"] == wc.hash, "dataset"].iloc[0] in ["covid_pbmc", "levine32"] else 20000,
    wildcard_constraints:
        hash = "|".join(tasks_df.loc[tasks_df["method"].isin(PY_METHODS), "hash"].tolist()) or "NOMATCH",
    conda: ENV_PY
    script: "scripts/run_method.py"


# ── Merge all results ─────────────────────────────────────────────────────────

rule merge:
    input:
        expand(os.path.join(RESULTS_DIR, "{hash}", "auroc.tsv"), hash=HASHES),
    output:
        tsv = os.path.join(RESULTS_DIR + "_all.tsv"),
    run:
        dfs = []
        for f in input:
            if os.path.exists(f) and os.path.getsize(f) > 0:
                try:
                    df = pd.read_table(f)
                    if len(df) > 0:
                        dfs.append(df)
                except Exception:
                    pass
        pd.concat(dfs).to_csv(output.tsv, sep="\t", index=False)


# ── Batch-effect experiment ───────────────────────────────────────────────────

if config["BATCH_EFFECT"]["enabled"]:
    batch_tasks_df = create_tasks_df(
        "config.yaml",
        datasets=config["BATCH_EFFECT"]["datasets"],
        extra_params={"batch_sd": config["BATCH_EFFECT"]["batch_sd_values"]},
    ) if False else pd.DataFrame()  # placeholder — see run_batch.sh

    rule run_batch_method:
        input:
            dataset = lambda wc: tasks_df.loc[tasks_df["hash"] == wc.hash, "dataset_path"].iloc[0],
        output:
            tsv = "data/batch_results/{hash}/batch{batch_sd}/auroc.tsv",
        params:
            task    = lambda wc: tasks_df.loc[tasks_df["hash"] == wc.hash].iloc[0].to_dict(),
            batch_sd = lambda wc: float(wc.batch_sd),
        conda: ENV_PY
        script: "scripts/run_method.py"


# ── Plotting ──────────────────────────────────────────────────────────────────

rule plot:
    input:
        tsv = "data/results_all.tsv",
    output:
        fig3 = "figures/fig3_synthetic_auroc.png",
        fig4 = "figures/fig4_real_auroc.png",
        fig5 = "figures/fig5_batch_auroc.png",
        fig6 = "figures/fig6_runtime.png",
    conda: ENV_PY
    script: "scripts/plot_results.py"


# ── Default target ────────────────────────────────────────────────────────────

rule all:
    input:
        os.path.join(RESULTS_DIR + "_all.tsv"),
        "figures/fig3_synthetic_auroc.png",
        "figures/fig4_real_auroc.png",
    default_target: True
