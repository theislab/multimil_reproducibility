"""
Standalone Milo implementation — no pertpy dependency.

Core Milo algorithm ported from pertpy.tools._milo (Apache 2.0 licence).
DA testing uses pydeseq2 (pure Python) instead of edgeR, so no R/rpy2 required.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from mudata import MuData
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import euclidean_distances

if TYPE_CHECKING:
    pass


class MiloStandalone:
    """Milo differential-abundance testing (pydeseq2 solver, no pertpy/rpy2 needed)."""

    # ------------------------------------------------------------------
    def load(self, adata: AnnData, feature_key: str = "rna") -> MuData:
        """Wrap AnnData in a MuData object expected by subsequent Milo steps."""
        return MuData({feature_key: adata, "milo": AnnData()})

    # ------------------------------------------------------------------
    def make_nhoods(
        self,
        adata: AnnData,
        neighbors_key: str | None = None,
        prop: float = 0.1,
        seed: int = 0,
        copy: bool = False,
    ):
        """Sample representative neighbourhood index cells on the KNN graph."""
        if copy:
            adata = adata.copy()

        if neighbors_key is None:
            try:
                use_rep = adata.uns["neighbors"]["params"]["use_rep"]
            except KeyError:
                use_rep = "X_pca"
            knn_graph = adata.obsp["connectivities"].copy()
        else:
            try:
                use_rep = adata.uns[neighbors_key]["params"]["use_rep"]
            except KeyError:
                use_rep = "X_pca"
            knn_graph = adata.obsp[neighbors_key + "_connectivities"].copy()

        X_dimred = adata.obsm[use_rep]
        n_ixs = int(np.round(adata.n_obs * prop))
        knn_graph[knn_graph != 0] = 1
        random.seed(seed)
        random_vertices = sorted(random.sample(range(adata.n_obs), k=n_ixs))
        ixs_nn = knn_graph[random_vertices, :]
        nz_rows, nz_cols = ixs_nn.nonzero()

        refined_vertices = np.empty(len(random_vertices))
        for i in range(len(random_vertices)):
            mask = nz_rows == i
            nn_ixs = nz_cols[mask]
            if len(nn_ixs) == 0:
                refined_vertices[i] = random_vertices[i]
                continue
            nh_pos = np.median(X_dimred[nn_ixs, :], axis=0).reshape(-1, 1)
            dists = euclidean_distances(X_dimred[nn_ixs, :], nh_pos.T)
            refined_vertices[i] = nn_ixs[dists.argmin()]

        refined_vertices = np.unique(refined_vertices.astype(int))
        refined_vertices.sort()

        adata.obsm["nhoods"] = knn_graph[:, refined_vertices]
        adata.obs["nhood_ixs_random"] = adata.obs_names.isin(
            adata.obs_names[random_vertices]
        ).astype(int)
        adata.obs["nhood_ixs_refined"] = adata.obs_names.isin(
            adata.obs_names[refined_vertices]
        ).astype(int)
        adata.uns["nhood_neighbors_key"] = neighbors_key

        # Store k-th NN distance for spatial FDR
        knn_dists = (
            adata.obsp["distances"]
            if neighbors_key is None
            else adata.obsp[neighbors_key + "_distances"]
        )
        nhood_mask = adata.obs["nhood_ixs_refined"] == 1
        dist_mat = knn_dists[np.asarray(nhood_mask), :]
        k_distances = dist_mat.max(1).toarray().ravel()
        adata.obs["nhood_kth_distance"] = 0.0
        adata.obs.loc[nhood_mask, "nhood_kth_distance"] = k_distances

        if copy:
            return adata

    # ------------------------------------------------------------------
    def count_nhoods(
        self,
        data: AnnData | MuData,
        sample_col: str,
        feature_key: str = "rna",
    ) -> MuData:
        """Build sample × neighbourhood count matrix."""
        if isinstance(data, MuData):
            adata = data[feature_key]
            is_mdata = True
        else:
            adata = data
            is_mdata = False

        nhoods = adata.obsm["nhoods"]
        sample_dummies = pd.get_dummies(adata.obs[sample_col])
        all_samples = sample_dummies.columns
        nhood_count_mat = nhoods.T.dot(csr_matrix(sample_dummies.values))

        sample_adata = AnnData(
            X=nhood_count_mat.T,
            obs=pd.DataFrame(index=all_samples),
        )
        sample_adata.uns["sample_col"] = sample_col
        sample_adata.var["index_cell"] = adata.obs_names[
            adata.obs["nhood_ixs_refined"] == 1
        ]
        sample_adata.var["kth_distance"] = adata.obs.loc[
            adata.obs["nhood_ixs_refined"] == 1, "nhood_kth_distance"
        ].values

        if is_mdata:
            data.mod["milo"] = sample_adata
            return data
        return MuData({feature_key: adata, "milo": sample_adata})

    # ------------------------------------------------------------------
    def da_nhoods(
        self,
        mdata: MuData,
        design: str,
        feature_key: str = "rna",
    ):
        """DA test on neighbourhoods using pydeseq2 (no R required).

        Adds logFC, PValue, SpatialFDR columns to mdata['milo'].var.
        """
        import re
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats

        sample_adata = mdata["milo"]
        adata = mdata[feature_key]

        # Parse covariates from design formula
        covariates = [
            x.strip() for x in re.split(r"\+|\*", design.lstrip("~ "))
        ]
        sample_col = sample_adata.uns["sample_col"]

        # Build sample-level metadata
        sample_obs = (
            adata.obs[covariates + [sample_col]]
            .drop_duplicates()
            .set_index(sample_col)
        )
        sample_adata.obs = sample_obs.loc[sample_adata.obs_names]

        count_mat = sample_adata.X.T.toarray()  # nhoods × samples
        lib_size = count_mat.sum(0)
        keep_smp = lib_size > 0
        keep_nhoods = count_mat[:, keep_smp].sum(1) > 0

        counts_sub = count_mat[keep_nhoods, :][:, keep_smp].T  # samples × nhoods
        metadata_sub = sample_adata.obs.loc[keep_smp]

        # pydeseq2 requires integer counts
        counts_df = pd.DataFrame(
            np.round(counts_sub).astype(int),
            index=metadata_sub.index,
            columns=sample_adata.var_names[keep_nhoods],
        )

        # Run DESeq2
        dds = DeseqDataSet(
            counts=counts_df,
            metadata=metadata_sub,
            design_factors=covariates,
        )
        dds.deseq2()

        # pydeseq2 >=0.5.x requires contrast=[factor, numerator, denominator]
        cond_col = covariates[-1]  # last covariate = the condition
        levels = sorted(metadata_sub[cond_col].unique().tolist())
        contrast = [cond_col, levels[1], levels[0]]
        stat_res = DeseqStats(dds, contrast=contrast)
        stat_res.summary()
        res_df = stat_res.results_df  # index = nhood names

        # Map back results
        sample_adata.var["logFC"] = np.nan
        sample_adata.var["PValue"] = np.nan
        sample_adata.var.loc[res_df.index, "logFC"] = res_df["log2FoldChange"].values
        sample_adata.var.loc[res_df.index, "PValue"] = res_df["pvalue"].values

        # Spatial FDR (density-weighted BH)
        self._graph_spatial_fdr(
            sample_adata,
            neighbors_key=adata.uns["nhood_neighbors_key"],
        )

    # ------------------------------------------------------------------
    def annotate_nhoods(
        self,
        mdata: MuData,
        anno_col: str,
        feature_key: str = "rna",
    ):
        """Label each neighbourhood by majority cell-type."""
        sample_adata = mdata["milo"]
        adata = mdata[feature_key]

        if pd.api.types.is_numeric_dtype(adata.obs[anno_col]):
            raise ValueError(f"{anno_col} is numeric; use annotate_nhoods_continuous instead.")

        anno_dummies = pd.get_dummies(adata.obs[anno_col])
        anno_count = adata.obsm["nhoods"].T.dot(csr_matrix(anno_dummies.values))
        anno_count_dense = anno_count.toarray()
        anno_sum = anno_count_dense.sum(1)
        anno_frac = np.divide(anno_count_dense, anno_sum[:, np.newaxis])

        frac_df = pd.DataFrame(
            anno_frac, columns=anno_dummies.columns, index=sample_adata.var_names
        )
        sample_adata.varm["frac_annotation"] = frac_df.values
        sample_adata.uns["annotation_labels"] = frac_df.columns.tolist()
        sample_adata.uns["annotation_obs"] = anno_col
        sample_adata.var["nhood_annotation"] = frac_df.idxmax(1)
        sample_adata.var["nhood_annotation_frac"] = frac_df.max(1)

    # ------------------------------------------------------------------
    def _graph_spatial_fdr(
        self,
        sample_adata: AnnData,
        neighbors_key: str | None = None,
    ):
        """Weighted Benjamini-Hochberg correction weighted by 1/kth_distance."""
        w = 1.0 / sample_adata.var["kth_distance"]
        w[np.isinf(w)] = 0.0

        pvalues = sample_adata.var["PValue"]
        keep = ~pvalues.isna()
        o = pvalues[keep].argsort()
        pv = pvalues[keep].iloc[o]
        ww = w[keep].iloc[o]

        adjp = np.zeros(len(o))
        adjp[o] = (ww.sum() * pv / np.cumsum(ww))[::-1].cummin()[::-1]
        adjp = np.minimum(adjp, 1.0)

        sample_adata.var["SpatialFDR"] = np.nan
        sample_adata.var.loc[keep, "SpatialFDR"] = adjp
