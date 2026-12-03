"""Build the feature tables: cells scaled on each well's controls, then construct and gene medians.

Available functions:
- scale_cells: Scale the filtered cells on each well's controls, then impute their missing values, with mantispy
- build_feature_table: Aggregate the scaled cells to constructs and genes
- profile_table: Write aggregated profiles as brieflow's construct or gene table
"""

import anndata as ad
import mantispy as mt
import numpy as np
import pandas as pd

from lib.aggregate.anndata_io import from_tables
from lib.aggregate.cell_data_utils import prepare_alignment_data, split_cell_data
from lib.aggregate.filter import WELL_COLS, harmonize_cell_data, well_names

NORMALIZE_METHODS = {"standard": "standardize", "mad": "mad_robustize"}


def scale_cells(adata: ad.AnnData, method: str) -> ad.AnnData:
    """Scale the filtered cells on each well's controls, then impute their missing values from neighbours across the combo.

    The feature table and align both read these cells. The scaling skips missing values and puts
    every well on its controls' scale, so the imputation's distances mix comparable features and
    its donors come from every well. A feature with no scale on a well's controls (no spread, or
    no control value) is NaN in every cell of that well, as mt.pp.normalize leaves a feature with
    no spread, and is not imputed there.

    Args:
        adata (ad.AnnData): Cells written by filter, with at least two control cells per well.
        method (str): feature_normalization, "standard" (mt.pp.normalize "standardize") or
            "mad" ("mad_robustize").

    Returns:
        ad.AnnData: A copy with the scaled, imputed X as float32; var gains
            "degenerate_scale" from mt.pp.normalize and "n_imputed", the values imputed per
            feature.

    Raises:
        ValueError: If a missing value outside the unscaled features has no donor among the
            cells mt.pp.impute samples.
    """
    if method not in NORMALIZE_METHODS:
        raise ValueError(f"Unknown scaling method: {method}. Use 'standard' or 'mad'.")
    # float32 as 1.5.2 scaled, so a feature constant up to float64 rounding has no spread
    cells = adata.copy()
    cells.X = np.asarray(cells.X, dtype=np.float32)
    # epsilon 0 as in 1.5.2; the default 1e-18 rescales features with a MAD that small
    mt.pp.normalize(
        cells,
        method=NORMALIZE_METHODS[method],
        by=WELL_COLS,
        reference="negcon",
        epsilon=0,
    )
    X = np.asarray(cells.X)
    wells = well_names(cells)
    controls = (cells.obs["Metadata_Control_Type"] == "negcon").to_numpy()
    unscaled = []
    n_missing = np.zeros(cells.n_vars, dtype=np.int64)
    for well in pd.unique(wells):
        rows = np.flatnonzero(wells == well)
        blank = np.isnan(X[rows[controls[rows]]]).all(axis=0)
        X[np.ix_(rows, blank)] = np.nan
        missing = np.isnan(X[rows]).sum(axis=0) * ~blank
        n_missing += missing
        unscaled.append((rows, blank))
        print(
            f"Well {well}: {int(blank.sum())} features with no scale on the controls are NaN, "
            f"{int(missing.sum())} missing values to impute"
        )
    if n_missing.any():
        mt.pp.impute(cells, method="knn", n_neighbors=5)
        X = np.asarray(cells.X)
        left = np.zeros(cells.n_vars, dtype=np.int64)
        for rows, blank in unscaled:
            X[np.ix_(rows, blank)] = np.nan
            left += np.isnan(X[rows]).sum(axis=0) * ~blank
        if left.any():
            raise ValueError(
                f"{int(left.sum())} missing values have no donor among the cells "
                f"mt.pp.impute samples: {', '.join(cells.var_names[left > 0][:10])}; "
                "lower drop_cols_threshold"
            )
    cells.var["n_imputed"] = n_missing
    print(
        f"Imputed {int(n_missing.sum())} values in {int((n_missing > 0).sum())} features "
        f"from neighbours across {len(unscaled)} wells"
    )
    return cells


def build_feature_table(
    adata: ad.AnnData,
    *,
    perturbation_name_col: str,
    perturbation_id_col: str | None,
    control_key: str | list,
    metadata_cols: list[str],
    batch_cols: list[str],
) -> tuple[ad.AnnData, pd.DataFrame, pd.DataFrame]:
    """Take construct and gene medians of the cells scaled on each well's controls.

    Args:
        adata (ad.AnnData): scale_cells' cells, with at least one row.
        perturbation_name_col (str): Column naming the perturbed gene.
        perturbation_id_col (str | None): Column naming the construct; None makes each
            perturbation its own construct.
        control_key (str | list): Control identifier, as prepare_alignment_data matches it.
        metadata_cols (list[str]): Metadata column names (load_metadata_cols).
        batch_cols (list[str]): Columns joined into the batch_values metadata column.

    Returns:
        tuple: (cells, construct_table, gene_table).
            cells: float32 X of the scaled cells in adata's row order, features sorted, var as
            scale_cells wrote it, and brieflow 1.5.2's feature-table metadata (float32 floats,
            batch_values, controls renamed "<name>_<id>").
            construct_table: perturbation_id_col (when set), perturbation_name_col,
            cell_count and the features, one row per construct in order of first cell.
            gene_table: perturbation_name_col, cell_count and the features; genes in order of
            first construct, then each control construct as its own row.
    """
    pert_id_col = perturbation_id_col or perturbation_name_col

    metadata, X, kept_metadata_cols, feature_cols = harmonize_cell_data(
        adata, metadata_cols
    )
    print(
        f"Number of metadata columns: {len(kept_metadata_cols)} | Number of feature columns: {len(feature_cols)}"
    )

    metadata, _ = split_cell_data(
        metadata[kept_metadata_cols],
        kept_metadata_cols,
        validate_dtypes=False,
        float32=True,
    )
    metadata, _ = prepare_alignment_data(
        metadata,
        metadata.iloc[:, :0],
        batch_cols,
        perturbation_name_col,
        control_key,
        pert_id_col,
    )
    features = X[:, adata.var_names.get_indexer(feature_cols)].astype(np.float32)
    cells = from_tables(
        adata,
        np.arange(adata.n_obs),
        metadata,
        pd.DataFrame(features, columns=feature_cols, copy=False),
    )
    del features
    cells.obs["Metadata_Label"] = metadata[perturbation_name_col].to_numpy()

    construct_by = ["Metadata_Label"]
    if perturbation_id_col is not None:
        construct_by.append("Metadata_sgRNA")
    constructs = mt.tl.aggregate(cells, by=construct_by, func="median", min_cells=1)
    genes = mt.tl.aggregate(
        constructs, by=["Metadata_Label"], func="median", min_cells=1
    )

    construct_names = {"Metadata_Label": perturbation_name_col}
    if perturbation_id_col is not None:
        construct_names = {"Metadata_sgRNA": pert_id_col, **construct_names}
    construct_order = np.argsort(_first_seen(constructs.obs, cells.obs, construct_by))
    gene_order = np.lexsort(
        (
            _first_seen(
                genes.obs,
                constructs.obs.iloc[construct_order],
                ["Metadata_Label"],
            ),
            (genes.obs["Metadata_Control_Type"] == "negcon").to_numpy(),
        )
    )
    return (
        cells,
        profile_table(constructs, construct_names, construct_order),
        profile_table(genes, {"Metadata_Label": perturbation_name_col}, gene_order),
    )


def _first_seen(
    profiles: pd.DataFrame, members: pd.DataFrame, by: list[str]
) -> np.ndarray:
    """Rank of each profile's key by its first appearance among the members' rows."""
    seen = pd.MultiIndex.from_frame(members[by].astype(str).drop_duplicates())
    return seen.get_indexer(pd.MultiIndex.from_frame(profiles[by].astype(str)))


def profile_table(
    profiles: ad.AnnData, names: dict[str, str], order: np.ndarray
) -> pd.DataFrame:
    """Profiles in order as brieflow's table: the renamed key columns, cell_count, then features."""
    obs = profiles.obs.iloc[order]
    table = pd.DataFrame(
        {name: np.asarray(obs[col], dtype=object) for col, name in names.items()}
    )
    table["cell_count"] = obs["Metadata_CellCount"].to_numpy().astype(int)
    features = pd.DataFrame(np.asarray(profiles.X)[order], columns=profiles.var_names)
    return pd.concat([table, features], axis=1)
