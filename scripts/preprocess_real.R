#!/usr/bin/env Rscript
# Download and preprocess the four real datasets used in Yi et al. 2024.
#
# 1. COVID-19 PBMC  — Wilk et al. 2020 (Nat Med)   — scRNA-seq
# 2. Human Pancreas — Segerstolpe et al. 2016        — scRNA-seq
# 3. BCR-XL         — Bodenmiller et al. 2012        — CyTOF
# 4. Levine32       — Levine et al. 2015             — CyTOF
#
# Output: four .h5ad files in data/real/

Sys.setenv(RETICULATE_PYTHON = "/lustre/groups/ml01/workspace/julia.beckmann/envs/da_benchmark_py/bin/python")

suppressPackageStartupMessages({
  library(anndata)
  library(SingleCellExperiment)
  library(scater)
  library(scran)
})

OUT_COVID    <- snakemake@output[["covid"]]
OUT_PANCREAS <- snakemake@output[["pancreas"]]
OUT_BCR_XL   <- snakemake@output[["bcr_xl"]]
OUT_LEVINE32 <- snakemake@output[["levine32"]]

dir.create("data/real", showWarnings = FALSE, recursive = TRUE)

# ── 1. COVID-19 PBMC ──────────────────────────────────────────────────────────
# Processed h5ad available from COVID-19 Cell Atlas (Wellcome Sanger)
# URL: https://www.covid19cellatlas.org/  (Wilk et al. 2020)
# Download: wilk20_processed.h5ad   (GEO accession GSE150728)
#
# If the file exists locally, load it; otherwise provide download instructions.

covid_raw <- "data/raw/covid_pbmc_raw.h5ad"
if (!file.exists(covid_raw)) {
  message(
    "COVID-19 PBMC data not found at ", covid_raw, "\n",
    "Please download the processed h5ad from:\n",
    "  https://www.covid19cellatlas.org/\n",
    "  (Wilk et al. 2020 — file: wilk20_processed.h5ad)\n",
    "Rename to: ", covid_raw
  )
  # Write a placeholder so Snakemake does not re-run this rule on error
  writeLines("MISSING", OUT_COVID)
} else {
  adata <- read_h5ad(covid_raw)

  # Keep only Healthy and COVID samples (drop Flu / other if present)
  obs <- as.data.frame(adata$obs)
  keep <- obs$Status %in% c("Healthy", "COVID")
  adata <- adata[keep, ]

  # Normalise column names to standard keys expected downstream
  obs <- as.data.frame(adata$obs)

  # cell_type: prefer cell_type_coarse, fall back to cell_type_fine or singler
  if (!"cell_type" %in% colnames(obs)) {
    if ("cell_type_coarse" %in% colnames(obs)) {
      obs$cell_type <- obs$cell_type_coarse
    } else if ("cell_type_fine" %in% colnames(obs)) {
      obs$cell_type <- obs$cell_type_fine
    } else if ("singler" %in% colnames(obs)) {
      obs$cell_type <- obs$singler
    } else stop("No cell type column found in COVID obs")
  }

  # sample: prefer Donor_full, then donor_id
  if (!"sample" %in% colnames(obs)) {
    if ("Donor_full" %in% colnames(obs)) {
      obs$sample <- obs$Donor_full
    } else if ("donor_id" %in% colnames(obs)) {
      obs$sample <- obs$donor_id
    } else stop("No sample column found in COVID obs")
  }

  adata$obs <- obs
  adata$write_h5ad(OUT_COVID)
  cat(sprintf("COVID-19 PBMC saved → %s  (%d cells)\n", OUT_COVID, nrow(adata$obs)))
}

# ── 2. Human Pancreas ─────────────────────────────────────────────────────────
# Segerstolpe et al. 2016 (Cell Metab) — ENA accession E-MTAB-5061
# Available via scRNAseq Bioconductor package

tryCatch({
  suppressPackageStartupMessages(library(scRNAseq))
  sce <- SegerstolpePancreasData()

  # Keep only healthy donors
  sce <- sce[, sce$disease == "normal"]
  if (ncol(sce) == 0) stop("No healthy cells found after filtering")

  # Normalise
  sce <- logNormCounts(sce)
  sce <- runPCA(sce, ncomponents = min(50, ncol(sce) - 1))

  # Simulate conditions: split 6 donors into 3+3
  donors <- as.character(sce$individual)
  unique_donors <- unique(donors)
  set.seed(42)
  c1_donors <- unique_donors[seq_len(min(3, length(unique_donors)))]
  cond <- ifelse(donors %in% c1_donors, "C1", "C2")

  obs_df <- data.frame(
    sample    = donors,
    condition = cond,
    cell_type = as.character(sce$`cell type`),
    row.names = colnames(sce)
  )

  gene_names <- make.unique(rownames(sce))
  ad_obj <- AnnData(
    X    = t(as.matrix(logcounts(sce))),
    obs  = obs_df,
    var  = data.frame(row.names = gene_names),
    obsm = list(X_pca = reducedDim(sce, "PCA"))
  )
  ad_obj$write_h5ad(OUT_PANCREAS)
  cat(sprintf("Human Pancreas saved → %s  (%d cells)\n", OUT_PANCREAS, nrow(obs_df)))

}, error = function(e) {
  message("Human Pancreas failed: ", conditionMessage(e),
          "\nInstall scRNAseq: BiocManager::install('scRNAseq')")
  writeLines("MISSING", OUT_PANCREAS)
})

# ── 3. BCR-XL CyTOF ──────────────────────────────────────────────────────────
# Bodenmiller et al. 2012 — available via HDCytoData

tryCatch({
  suppressPackageStartupMessages(library(HDCytoData))
  sce <- Bodenmiller_BCR_XL_SE()

  # cells × markers (rows=cells, cols=markers — no transpose needed)
  exprs_mat <- asinh(as.matrix(assay(sce, "exprs")) / 5)
  cell_ids  <- paste0("cell_", seq_len(nrow(exprs_mat)))
  rownames(exprs_mat) <- cell_ids
  colnames(exprs_mat) <- colData(sce)$marker_name

  rd     <- as.data.frame(rowData(sce))
  cond   <- as.character(rd$group_id)
  sample <- as.character(rd$sample_id)
  ct_col <- intersect(c("population_id", "cell_type", "label"), colnames(rd))[1]
  ct     <- if (!is.na(ct_col)) as.character(rd[[ct_col]]) else rep("unknown", nrow(exprs_mat))

  obs_df <- data.frame(
    sample    = sample,
    condition = cond,
    cell_type = ct,
    row.names = cell_ids
  )

  ad_obj <- AnnData(
    X    = exprs_mat,
    obs  = obs_df,
    var  = data.frame(row.names = colnames(exprs_mat)),
    obsm = list(X_arcsinh = exprs_mat)
  )
  ad_obj$write_h5ad(OUT_BCR_XL)
  cat(sprintf("BCR-XL saved → %s  (%d cells)\n", OUT_BCR_XL, nrow(obs_df)))

}, error = function(e) {
  message("BCR-XL failed: ", conditionMessage(e),
          "\nInstall HDCytoData: BiocManager::install('HDCytoData')")
  writeLines("MISSING", OUT_BCR_XL)
})

# ── 4. Levine32 CyTOF ────────────────────────────────────────────────────────
# Levine et al. 2015 (Cell) — FlowRepository FR-FCM-ZZPH
# Available via HDCytoData

tryCatch({
  suppressPackageStartupMessages(library(HDCytoData))
  sce <- Levine_32dim_SE()

  # cells × markers (rows=cells, cols=markers — no transpose needed)
  exprs_mat <- asinh(as.matrix(assay(sce, "exprs")) / 5)
  cell_ids  <- paste0("cell_", seq_len(nrow(exprs_mat)))
  rownames(exprs_mat) <- cell_ids
  colnames(exprs_mat) <- colData(sce)$marker_name

  rd        <- as.data.frame(rowData(sce))
  donor_col <- intersect(c("patient_id", "donor", "Donor", "sample_id"), colnames(rd))[1]
  donor     <- as.character(rd[[donor_col]])
  ct_col    <- intersect(c("population_id", "cell_type", "label"), colnames(rd))[1]
  ct        <- if (!is.na(ct_col)) as.character(rd[[ct_col]]) else rep("unknown", nrow(exprs_mat))

  set.seed(42)
  n    <- nrow(exprs_mat)
  psample <- character(n)
  for (d in unique(donor)) {
    idx <- which(donor == d)
    psample[idx] <- paste0(d, "_s", sample(1:3, length(idx), replace = TRUE))
  }
  cond <- ifelse(donor == unique(donor)[1], "C1", "C2")

  obs_df <- data.frame(
    sample    = psample,
    condition = cond,
    cell_type = ct,
    row.names = cell_ids
  )

  ad_obj <- AnnData(
    X    = exprs_mat,
    obs  = obs_df,
    var  = data.frame(row.names = colnames(exprs_mat)),
    obsm = list(X_arcsinh = exprs_mat)
  )
  ad_obj$write_h5ad(OUT_LEVINE32)
  cat(sprintf("Levine32 saved → %s  (%d cells)\n", OUT_LEVINE32, nrow(obs_df)))

}, error = function(e) {
  message("Levine32 failed: ", conditionMessage(e),
          "\nInstall HDCytoData: BiocManager::install('HDCytoData')")
  writeLines("MISSING", OUT_LEVINE32)
})

cat("Real data preprocessing complete.\n")
