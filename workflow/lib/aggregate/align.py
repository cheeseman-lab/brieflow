"""Align the filtered cells: perturbation score, per-well scaling, PCA and TVN, through mantispy.

Available functions:
- feature_table_cells: The filtered cells' metadata with the feature table's scaled, imputed values
- align_cells: Score, scale, reduce and align the filtered cells with mantispy and scanpy
- perturbation_scores: Each cell's perturbation score and its gene's AUC
- fit_pca: scanpy's PCA, keeping the components 1.5.2's variance_or_ncomp kept
"""

import copy

import anndata as ad
import mantispy as mt
import numpy as np
import pandas as pd
import scanpy as sc

from lib.aggregate.anndata_io import from_tables
from lib.aggregate.cell_data_utils import prepare_alignment_data, split_cell_data
from lib.aggregate.filter import WELL_COLS, harmonize_cell_data

SCORE_COLS = ["perturbation_score", "perturbation_auc"]


def feature_table_cells(filtered: ad.AnnData, features: ad.AnnData) -> ad.AnnData:
    """The filtered cells' metadata with the feature table's X: scale_cells' cells, computed once.

    The feature table's object holds its own metadata (controls renamed), so obs and the
    brieflow record come from the filtered object, which may be backed.

    Args:
        filtered (ad.AnnData): Cells written by filter.
        features (ad.AnnData): The same cells written by generate_feature_table.

    Returns:
        ad.AnnData: filtered's obs and uns, features' X, var and mantispy records.

    Raises:
        ValueError: If the two objects hold different cells.
    """
    if not filtered.obs_names.equals(features.obs_names):
        raise ValueError("The feature table holds other cells than filter wrote")
    uns = copy.deepcopy(dict(filtered.uns))
    uns["mantispy"] = copy.deepcopy(dict(features.uns["mantispy"]))
    return ad.AnnData(
        X=np.asarray(features.X),
        obs=filtered.obs.copy(),
        var=features.var.copy(),
        uns=uns,
    )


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
    ps_n_folds: int,
    ps_min_cells: int,
) -> ad.AnnData:
    """Score, scale, reduce and align the filtered cells, in the order of brieflow 1.5.2's align.

    Args:
        adata (ad.AnnData): The filtered cells scaled and imputed by scale_cells
            (feature_table_cells), with at least one row; a feature is either NaN in every
            cell of a well or in none.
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
        ps_n_folds (int): Cross-validation folds of the perturbation score.
        ps_min_cells (int): Cells a gene needs to be scored, counting only its own cells
            (1.5.2 also counted its control sample).

    Returns:
        ad.AnnData: Every cell of adata, in its order. X and obsm["X_tvn"] hold the TVN
            components PC_0 ... PC_n and obsm["X_pca"] the PCA components. obs holds 1.5.2's
            aligned metadata (float32 floats, perturbation_score, perturbation_auc,
            batch_values, controls renamed) and adata's other columns.
            uns["pca"] holds the PCA variance, uns["mantispy"] the mantispy records.
    """
    metadata, _, kept_metadata_cols, feature_cols = harmonize_cell_data(
        adata, metadata_cols
    )
    cells = adata[:, feature_cols].copy()

    table = metadata[kept_metadata_cols].reset_index(drop=True)
    for col in SCORE_COLS:
        table[col] = np.nan
    if not skip_perturbation_score:
        table[SCORE_COLS] = perturbation_scores(cells, ps_n_folds, ps_min_cells)

    mt.pp.normalize(cells, method="standardize", by=WELL_COLS, reference=None)
    degenerate = cells.var["degenerate_scale"].to_numpy()
    _report_dropped(cells.var, degenerate)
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
        np.arange(adata.n_obs),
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


def _report_dropped(var: pd.DataFrame, dropped: np.ndarray) -> None:
    """Print the features left out of PCA, why some well gives them no scale, and which wells."""
    print(
        f"Dropping {int(dropped.sum())} features from PCA for the whole combo, "
        "as some well gives them no scale"
    )
    explained = np.zeros(len(var), dtype=bool)
    for col, reason in [
        ("unscaled_no_spread", "no spread among a well's controls"),
        ("unscaled_few_controls", "fewer than 2 measured control values in a well"),
    ]:
        wells = var[col].astype(str).to_numpy()
        hit = dropped & (wells != "")
        explained |= hit
        listing = ", ".join(
            f"{name} ({w})" for name, w in zip(var.index[hit], wells[hit])
        )
        print(f"  {reason}: {int(hit.sum())}: {listing}")
    other = dropped & ~explained
    print(
        f"  no spread among a well's cells: {int(other.sum())}: {', '.join(var.index[other])}"
    )


def perturbation_scores(cells: ad.AnnData, n_folds: int, min_cells: int) -> np.ndarray:
    """Each cell's perturbation score and its gene's AUC, from mt.tl.perturbation_score.

    The score reads the features scaled on each well's controls, as mantispy expects, without
    the features that have no spread among some well's controls.

    Args:
        cells (ad.AnnData): scale_cells' cells, with Metadata_Gene, Metadata_Control_Type
            and the well columns. The per-gene table is added to
            uns["mantispy"]["perturbation_score"].
        n_folds (int): Cross-validation folds.
        min_cells (int): Cells a gene needs to be scored; fewer leaves it unscored.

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
        n_features=200,
        n_folds=n_folds,
        min_cells=min_cells,
        seed=0,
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
        cells.obsm["X_pca"] = np.ascontiguousarray(cells.obsm["X_pca"][:, :n_comps])
        cells.varm["PCs"] = cells.varm["PCs"][:, :n_comps]
        for key in ["variance", "variance_ratio"]:
            cells.uns["pca"][key] = cells.uns["pca"][key][:n_comps]
    return n_comps
