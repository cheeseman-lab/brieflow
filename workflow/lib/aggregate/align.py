"""Align the filtered cells: perturbation score, per-well scaling, PCA and TVN, through mantispy.

Available functions:
- align_cells: Score, scale, reduce and align the filtered cells with mantispy and scanpy
- perturbation_scores: Each cell's perturbation score and its gene's AUC
- fit_pca: scanpy's PCA, keeping the components 1.5.2's variance_or_ncomp kept
"""

import anndata as ad
import mantispy as mt
import numpy as np
import pandas as pd
import scanpy as sc

from lib.aggregate.anndata_io import from_tables, to_metadata
from lib.aggregate.cell_data_utils import prepare_alignment_data, split_cell_data
from lib.aggregate.filter import WELL_COLS, harmonize_cell_data

# 1.5.2 scored a gene from 100 cells counting its equal-sized control sample, with 10 folds
# from 200 such cells and 5 below; mantispy counts the gene's own cells and takes one fold count
PERTURBATION_SCORE_ARGS = {"n_features": 200, "n_folds": 10, "min_cells": 50}
SCORE_COLS = ["perturbation_score", "perturbation_auc"]


def align_cells(
    adata: ad.AnnData,
    *,
    perturbation_name_col: str,
    perturbation_id_col: str | None,
    control_key: str | list,
    metadata_cols: list[str],
    batch_cols: list[str],
    variance_or_ncomp: float | int | None,
    tvn_batch_correction: bool,
    skip_perturbation_score: bool,
    drop_cols_threshold: float | None = None,
) -> ad.AnnData:
    """Score, scale, reduce and align the filtered cells, in the order of brieflow 1.5.2's align.

    Args:
        adata (ad.AnnData): Cells written by filter, with at least one row.
        perturbation_name_col (str): Column naming the perturbed gene.
        perturbation_id_col (str | None): Column naming the construct; when set, controls are
            renamed "<name>_<id>" in the metadata.
        control_key (str | list): Control identifier, as prepare_alignment_data matches it.
        metadata_cols (list[str]): Metadata column names (load_metadata_cols).
        batch_cols (list[str]): Columns joined into the batch_values metadata column.
        variance_or_ncomp (float | int | None): PCA components to keep (fit_pca).
        tvn_batch_correction (bool): Align each Metadata_Batch's controls onto the pooled
            controls (TVN with CORAL); False fits one TVN on the pooled controls.
        skip_perturbation_score (bool): Leave perturbation_score and perturbation_auc missing.
        drop_cols_threshold (float | None): Pool-level NaN fraction at or above which a
            feature is dropped (harmonize_cell_data).

    Returns:
        ad.AnnData: The cells without a missing feature value, in adata's order. X and
            obsm["X_tvn"] hold the TVN components PC_0 ... PC_n and obsm["X_pca"] the PCA
            components. obs holds 1.5.2's aligned metadata (float32 floats, perturbation_score,
            perturbation_auc, batch_values, controls renamed) and adata's other columns.
            uns["pca"] holds the PCA variance, uns["mantispy"] the mantispy records.
    """
    metadata = to_metadata(adata)
    X = np.asarray(adata.X)
    kept_metadata_cols, feature_cols, _ = harmonize_cell_data(
        pd.concat(
            [metadata, pd.DataFrame(X, columns=adata.var_names, copy=False)],
            axis=1,
            copy=False,
        ),
        metadata_cols,
        drop_cols_threshold=drop_cols_threshold,
    )
    unlisted = [col for col in feature_cols if col not in adata.var_names]
    if unlisted:
        raise ValueError(f"Metadata columns missing from metadata_cols_fp: {unlisted}")
    rows = np.flatnonzero(
        ~np.isnan(X)[:, adata.var_names.get_indexer(feature_cols)].any(axis=1)
    )
    if len(rows) < adata.n_obs:
        print(f"[pool] dropped {adata.n_obs - len(rows)} rows with residual NaN")
    cells = adata[rows, feature_cols].copy()

    table = metadata.iloc[rows][kept_metadata_cols].reset_index(drop=True)
    for col in SCORE_COLS:
        table[col] = np.nan
    if not skip_perturbation_score:
        table[SCORE_COLS] = perturbation_scores(cells)

    mt.pp.normalize(cells, method="standardize", by=WELL_COLS, reference=None)
    degenerate = cells.var["degenerate_scale"].to_numpy()
    print(f"Dropping {int(degenerate.sum())} features with no spread in some well")
    cells = cells[:, ~degenerate].copy()
    if np.isnan(cells.X).any():
        raise ValueError("Missing values remain after scaling each well")

    n_comps = fit_pca(cells, variance_or_ncomp)
    print(f"Kept {n_comps} PCA components of {cells.n_vars} features")
    batch_key = "Metadata_Batch"
    if not tvn_batch_correction:
        batch_key = "Metadata_TVNBatch"
        cells.obs[batch_key] = "all"
    mt.pp.tvn(
        cells, batch_key=batch_key, reference="negcon", use_rep="X_pca", epsilon=0.5
    )

    metadata, _ = split_cell_data(
        table, metadata_cols + SCORE_COLS, validate_dtypes=False, float32=True
    )
    metadata, _ = prepare_alignment_data(
        metadata,
        metadata.iloc[:, :0],
        batch_cols,
        perturbation_name_col,
        control_key,
        perturbation_id_col,
    )
    embedding = cells.obsm["X_tvn"]
    aligned = from_tables(
        adata,
        rows,
        metadata,
        pd.DataFrame(embedding, columns=[f"PC_{j}" for j in range(embedding.shape[1])]),
        rep="X_tvn",
    )
    aligned.obsm["X_pca"] = cells.obsm["X_pca"]
    aligned.uns["pca"] = {
        key: cells.uns["pca"][key] for key in ["variance", "variance_ratio"]
    }
    aligned.uns["mantispy"] = cells.uns["mantispy"]
    return aligned


def perturbation_scores(cells: ad.AnnData) -> np.ndarray:
    """Each cell's perturbation score and its gene's AUC, from mt.tl.perturbation_score.

    The score reads the features scaled on each well's controls, as mantispy expects, without
    the features that have no spread among some well's controls.

    Args:
        cells (ad.AnnData): Cells without missing values, with Metadata_Gene,
            Metadata_Control_Type and the well columns. The per-gene table is added to
            uns["mantispy"]["perturbation_score"].

    Returns:
        np.ndarray: (n_obs, 2) score and AUC, missing for controls and unscored genes.
    """
    scored = mt.pp.normalize(
        cells, method="standardize", by=WELL_COLS, reference="negcon", copy=True
    )
    scored = scored[:, ~scored.var["degenerate_scale"].to_numpy()].copy()
    mt.tl.perturbation_score(
        scored,
        groupby="Metadata_Gene",
        reference="negcon",
        replicate=None,
        seed=0,
        **PERTURBATION_SCORE_ARGS,
    )
    table = scored.uns["mantispy"]["perturbation_score"]
    cells.uns.setdefault("mantispy", {})["perturbation_score"] = table
    auc = (
        cells.obs["Metadata_Gene"]
        .astype(str)
        .map(table.set_index("group")["auc"])
        .where((cells.obs["Metadata_Control_Type"] != "negcon").to_numpy())
    )
    return np.column_stack(
        [scored.obs["perturbation_score"].to_numpy(), auc.to_numpy(dtype=float)]
    )


def fit_pca(cells: ad.AnnData, variance_or_ncomp: float | int | None) -> int:
    """Write scanpy's PCA of X to obsm["X_pca"], keeping the components 1.5.2's PCA kept.

    Args:
        cells (ad.AnnData): Scaled cells without missing values.
        variance_or_ncomp (float | int | None): As sklearn's PCA(n_components=...): a float in
            (0, 1) keeps the fewest components whose cumulative explained variance share
            exceeds it, an int keeps that many, and None keeps them all.

    Returns:
        int: The number of components kept.
    """
    full = min(cells.shape)
    share = isinstance(variance_or_ncomp, float) and 0 < variance_or_ncomp < 1
    if share or variance_or_ncomp is None:
        n_comps = full
    elif isinstance(variance_or_ncomp, int) and not isinstance(variance_or_ncomp, bool):
        n_comps = variance_or_ncomp
    else:
        raise ValueError(
            "variance_or_ncomp must be a float in (0, 1), an integer or null, "
            f"got {variance_or_ncomp!r}"
        )
    sc.pp.pca(cells, n_comps=n_comps, svd_solver="covariance_eigh", dtype=np.float64)
    if share:
        cumulative = np.cumsum(cells.uns["pca"]["variance_ratio"])
        # side="right": the share must be exceeded, as sklearn's PCA selects
        n_comps = min(
            int(np.searchsorted(cumulative, variance_or_ncomp, side="right")) + 1, full
        )
        cells.obsm["X_pca"] = cells.obsm["X_pca"][:, :n_comps]
        cells.varm["PCs"] = cells.varm["PCs"][:, :n_comps]
        for key in ["variance", "variance_ratio"]:
            cells.uns["pca"][key] = cells.uns["pca"][key][:n_comps]
    return n_comps
