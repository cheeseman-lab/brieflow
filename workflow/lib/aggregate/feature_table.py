"""Build the feature tables: cells scaled on each well's controls, then construct and gene medians.

Available functions:
- build_feature_table: Normalize the filtered cells with mantispy and aggregate them to constructs and genes
- missing_control_wells: List the wells that hold no control cells
"""

import anndata as ad
import mantispy as mt
import numpy as np
import pandas as pd

from lib.aggregate.align import prepare_alignment_data
from lib.aggregate.anndata_io import from_tables, to_metadata
from lib.aggregate.cell_data_utils import split_cell_data
from lib.aggregate.filter import WELL_COLS, harmonize_cell_data

NORMALIZE_METHODS = {"standard": "standardize", "mad": "mad_robustize"}


def build_feature_table(
    adata: ad.AnnData,
    method: str,
    *,
    perturbation_name_col: str,
    perturbation_id_col: str | None,
    control_key: str | list,
    metadata_cols: list[str],
    batch_cols: list[str],
    drop_cols_threshold: float | None = None,
) -> tuple[ad.AnnData, pd.DataFrame, pd.DataFrame]:
    """Scale the filtered cells on each well's controls, then take construct and gene medians.

    Args:
        adata (ad.AnnData): Cells written by filter, with at least one row.
        method (str): feature_normalization, "standard" (mt.pp.normalize "standardize") or
            "mad" ("mad_robustize").
        perturbation_name_col (str): Column naming the perturbed gene.
        perturbation_id_col (str | None): Column naming the construct; None makes each
            perturbation its own construct.
        control_key (str | list): Control identifier, as prepare_alignment_data matches it.
        metadata_cols (list[str]): Metadata column names (load_metadata_cols).
        batch_cols (list[str]): Columns joined into the batch_values metadata column.
        drop_cols_threshold (float | None): Pool-level NaN fraction at or above which a
            feature is dropped (harmonize_cell_data).

    Returns:
        tuple: (cells, construct_table, gene_table).
            cells: float32 X of the normalized cells in adata's row order, features sorted,
            var["degenerate_scale"] from mt.pp.normalize, and brieflow 1.5.2's feature-table
            metadata (float32 floats, batch_values, controls renamed "<name>_<id>").
            construct_table: perturbation_id_col (when set), perturbation_name_col,
            cell_count and the features, one row per construct in order of first cell.
            gene_table: perturbation_name_col, cell_count and the features; genes in order of
            first construct, then each control construct as its own row.
    """
    if method not in NORMALIZE_METHODS:
        raise ValueError(f"Unknown scaling method: {method}. Use 'standard' or 'mad'.")
    pert_id_col = perturbation_id_col or perturbation_name_col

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
    # zeros, not empty: take casts the output buffer, and garbage in it raises cast warnings
    features = np.zeros((adata.n_obs, len(feature_cols)), dtype=np.float32)
    np.take(
        X, adata.var_names.get_indexer(feature_cols), axis=1, out=features, mode="clip"
    )
    cells = from_tables(
        adata,
        np.arange(adata.n_obs),
        metadata,
        pd.DataFrame(features, columns=feature_cols, copy=False),
    )
    del features
    cells.obs["Metadata_Label"] = metadata[perturbation_name_col].to_numpy()

    empty = missing_control_wells(cells)
    if empty:
        raise ValueError(f"No control cells in {', '.join(empty)}")
    # epsilon 0 as in 1.5.2; the default 1e-18 rescales features with a MAD that small
    mt.pp.normalize(
        cells,
        method=NORMALIZE_METHODS[method],
        by=WELL_COLS,
        reference="negcon",
        epsilon=0,
    )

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
        _profile_table(constructs, construct_names, construct_order),
        _profile_table(genes, {"Metadata_Label": perturbation_name_col}, gene_order),
    )


def missing_control_wells(adata: ad.AnnData) -> list[str]:
    """List the wells of adata without a negcon cell, as "<plate>_<well>".

    Args:
        adata (ad.AnnData): Cells with Metadata_Plate, Metadata_Well and Metadata_Control_Type.

    Returns:
        list[str]: The wells without controls, in order of their first cell.
    """
    obs = adata.obs
    wells = (
        obs["Metadata_Plate"].astype(str) + "_" + obs["Metadata_Well"].astype(str)
    ).to_numpy()
    controls = set(wells[(obs["Metadata_Control_Type"] == "negcon").to_numpy()])
    return [well for well in pd.unique(wells) if well not in controls]


def _first_seen(
    profiles: pd.DataFrame, members: pd.DataFrame, by: list[str]
) -> np.ndarray:
    """Rank of each profile's key by its first appearance among the members' rows."""
    seen = pd.MultiIndex.from_frame(members[by].astype(str).drop_duplicates())
    return seen.get_indexer(pd.MultiIndex.from_frame(profiles[by].astype(str)))


def _profile_table(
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
