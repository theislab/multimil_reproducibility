"""
Build a marker-only variant of bcr_xl.h5ad for the barcode-contamination check
raised in review: obsm['X_arcsinh'] has 35 channels, of which 11 are technical
(Time, Cell_length, DNA-1, DNA-2, BC1-BC7) rather than biological measurements.
BC1-BC7 in particular are a per-sample combinatorial barcode -> sample identity
is literally encoded in 7 of the 35 embedding dimensions.

This writes data/real/bcr_xl_markers24.h5ad, identical to bcr_xl.h5ad except
obsm['X_arcsinh'] is subset to the 24 true marker channels (10 cell-type +
14 signalling), so DA methods build their kNN graph on biology only.

Usage: python scripts/make_bcr_xl_markers_only.py
"""
import anndata as ad

TECHNICAL = ['Time', 'Cell_length', 'DNA-1', 'DNA-2',
             'BC1', 'BC2', 'BC3', 'BC4', 'BC5', 'BC6', 'BC7']

adata = ad.read_h5ad('data/real/bcr_xl.h5ad')
assert adata.obsm['X_arcsinh'].shape[1] == adata.n_vars, "var_names must align with X_arcsinh columns"

keep_mask = ~adata.var_names.isin(TECHNICAL)
markers = adata.var_names[keep_mask].tolist()
assert len(markers) == 24, f"expected 24 marker channels, got {len(markers)}: {markers}"

adata.obsm['X_arcsinh'] = adata.obsm['X_arcsinh'][:, keep_mask]
adata = adata[:, keep_mask].copy()  # keep .var/.X consistent with the subset too

print(f"Kept {len(markers)} marker channels:", markers)
print(f"Dropped {(~keep_mask).sum()} technical channels")
print("New X_arcsinh shape:", adata.obsm['X_arcsinh'].shape)

adata.write_h5ad('data/real/bcr_xl_markers24.h5ad')
print("Wrote data/real/bcr_xl_markers24.h5ad")
