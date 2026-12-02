"""Convert brieflow's single-cell tables to and from mantispy AnnData objects.

The single-cell object keeps brieflow's feature names as var_names and every brieflow
metadata column in obs under its own name, next to the Metadata_ columns mantispy reads.
"""

import copy

import anndata as ad
import mantispy as mt
import numpy as np
import pandas as pd

from lib.aggregate.align import prepare_alignment_data
from lib.aggregate.cell_data_utils import (
    channel_combo_subset,
    compartment_combo_subset,
    control_mask,
    parse_channel_combo,
    plate_well_order,
)


def to_anndata(
    metadata: pd.DataFrame,
    features: pd.DataFrame,
    perturbation_name_col: str,
    perturbation_id_col: str | None,
    control_key: str,
    batch_cols: list[str],
    sort_wells: bool = True,
) -> ad.AnnData:
    """Build a stamped single-cell AnnData from brieflow's metadata and feature tables.

    Args:
        metadata (pd.DataFrame): Cell metadata, row-aligned with features.
        features (pd.DataFrame): Cell features; their names become var_names unchanged.
        perturbation_name_col (str): Column naming the perturbed gene.
        perturbation_id_col (str | None): Column naming the guide; Metadata_sgRNA is
            omitted when None.
        control_key (str | list): Control identifier, matched as prepare_alignment_data does.
        batch_cols (list[str]): Columns joined with "_" into Metadata_Batch.
        sort_wells (bool): Order the cells by plate, well, then input order; False keeps the
            input order.

    Returns:
        ad.AnnData: Cells in that order, X the features as float64,
            obs every metadata column plus Metadata_Plate, Metadata_Well, Metadata_Gene,
            Metadata_sgRNA, Metadata_Control_Type, Metadata_Control, Metadata_Batch and
            Metadata_Label, stamped at object resolution with feature_kind "measurement".
    """
    order = plate_well_order(metadata) if sort_wells else np.arange(len(metadata))
    if not np.array_equal(order, np.arange(len(order))):
        metadata = metadata.iloc[order]
        features = features.iloc[order]
    metadata = metadata.reset_index(drop=True)

    labelled, _ = prepare_alignment_data(
        metadata,
        features.iloc[:, :0],
        batch_cols,
        perturbation_name_col,
        control_key,
        perturbation_id_col,
    )
    is_control = control_mask(
        metadata[perturbation_name_col], control_key, match="startswith"
    ).to_numpy()

    obs = _writable_obs(metadata)
    obs["Metadata_Plate"] = metadata["plate"].to_numpy()
    obs["Metadata_Well"] = metadata["well"].to_numpy()
    obs["Metadata_Gene"] = metadata[perturbation_name_col].to_numpy()
    if perturbation_id_col is not None:
        obs["Metadata_sgRNA"] = metadata[perturbation_id_col].to_numpy()
    obs["Metadata_Control_Type"] = np.where(is_control, "negcon", "treatment")
    obs["Metadata_Control"] = is_control
    obs["Metadata_Batch"] = labelled["batch_values"].to_numpy()
    obs["Metadata_Label"] = labelled[perturbation_name_col].to_numpy()
    obs.index = pd.Index(
        metadata[["plate", "well", "tile", "cell_0"]].astype(str).agg("_".join, axis=1)
    )

    var = pd.DataFrame(
        {"brieflow_dtype": features.dtypes.astype(str).to_numpy()},
        index=features.columns,
    )
    adata = ad.AnnData(obs=obs, var=var)
    # merge can match several SBS reads to one phenotype cell; those rows get suffixed names
    adata.obs_names_make_unique()
    adata.uns["brieflow"] = _metadata_record(metadata)
    # stamp validates a full copy of the object, so X joins after it and is checked in place
    adata = mt.io.stamp(
        adata,
        resolution="object",
        feature_kind="measurement",
        object_type="cell",
        copy=True,
    )
    adata.X = features.to_numpy(dtype=np.float64)
    mt.io.validate(adata, raise_on_error=True)
    return adata


def to_tables(
    adata: ad.AnnData, rep: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recover brieflow's metadata and feature tables from an object built by to_anndata.

    Args:
        adata (ad.AnnData): Object built by to_anndata, or a row/column subset of one.
        rep (str | None): obsm key to return as features instead of X, e.g. "X_tvn".

    Returns:
        tuple: (metadata, features) with the added Metadata_ columns removed and the
            original dtypes restored; with rep, the features are named PC_0 ... PC_n.
    """
    metadata = to_metadata(adata)

    if rep is not None:
        embedding = np.asarray(adata.obsm[rep])
        features = pd.DataFrame(
            embedding, columns=[f"PC_{i}" for i in range(embedding.shape[1])]
        )
        return metadata, features

    features = pd.DataFrame(np.asarray(adata.X), columns=adata.var_names).astype(
        dict(zip(adata.var_names, adata.var["brieflow_dtype"]))
    )
    return metadata, features


def to_metadata(adata: ad.AnnData) -> pd.DataFrame:
    """Recover brieflow's metadata table from an object's obs, as to_tables does, without reading X.

    Args:
        adata (ad.AnnData): Object built by to_anndata or from_tables, in memory or backed.

    Returns:
        pd.DataFrame: The metadata with the added Metadata_ columns removed and the original
            dtypes restored.
    """
    record = adata.uns["brieflow"]
    metadata_dtypes = dict(zip(record["metadata_cols"], record["metadata_dtypes"]))
    metadata = (
        pd.DataFrame(adata.obs[list(metadata_dtypes)])
        .reset_index(drop=True)
        .astype(metadata_dtypes)
    )
    # missing text and nullable-boolean values come back as None, as parquet reads them
    object_cols = [col for col, dtype in metadata_dtypes.items() if dtype == "object"]
    metadata[object_cols] = metadata[object_cols].where(
        metadata[object_cols].notna(), None
    )
    return metadata


def to_cell_data(adata: ad.AnnData, rep: str | None = None) -> pd.DataFrame:
    """Recover the single table brieflow wrote to parquet: to_tables' metadata, then features.

    Args:
        adata (ad.AnnData): Object built by to_anndata or from_tables, or a subset of one.
        rep (str | None): obsm key to return as features instead of X, e.g. "X_tvn".

    Returns:
        pd.DataFrame: Metadata and feature columns side by side, sharing to_tables' memory.
    """
    return pd.concat(to_tables(adata, rep), axis=1, copy=False)


def to_well_tables(adata: ad.AnnData, wells: list[tuple]) -> list[pd.DataFrame]:
    """Recover the per-well tables brieflow 1.5.2's filter wrote, from a filtered object.

    Args:
        adata (ad.AnnData): Object written by filter, with uns["brieflow"]["dropped_by_well"]
            and uns["brieflow"]["empty_wells"].
        wells (list[tuple]): (plate, well) pairs; a well without cells gives a table without
            rows, with the columns and dtypes of the empty file 1.5.2 wrote for it.

    Returns:
        list[pd.DataFrame]: One table per listed well, metadata then features, without the
            features that well dropped.
    """
    cell_data = to_cell_data(adata)
    dropped_by_well = adata.uns["brieflow"].get("dropped_by_well", {})
    empty_wells = adata.uns["brieflow"].get("empty_wells", {})
    names = (
        cell_data["plate"].astype(str) + "_" + cell_data["well"].astype(str)
    ).to_numpy()
    positions = pd.Series(np.arange(len(names))).groupby(names).indices
    tables = []
    for plate, well in wells:
        name = f"{plate}_{well}"
        if name in empty_wells:
            schema = zip(empty_wells[name]["columns"], empty_wells[name]["dtypes"])
            tables.append(pd.DataFrame({c: pd.Series(dtype=d) for c, d in schema}))
            continue
        dropped = list(dropped_by_well.get(name, []))
        rows = positions.get(name, np.array([], dtype=int))
        tables.append(cell_data.iloc[rows].drop(columns=dropped).reset_index(drop=True))
    return tables


def from_tables(
    like: ad.AnnData,
    rows: np.ndarray,
    metadata: pd.DataFrame,
    features: pd.DataFrame,
    rep: str | None = None,
) -> ad.AnnData:
    """Build an object from brieflow tables computed on some of another object's cells.

    Args:
        like (ad.AnnData): Object built by to_anndata that the tables were computed from.
        rows (np.ndarray): Position in like of each table row.
        metadata (pd.DataFrame): The rows' brieflow metadata; it replaces like's.
        features (pd.DataFrame): The rows' features, stored as X. Without rep they must be
            features of like, and keep its var annotation.
        rep (str | None): obsm key that also holds the features, for an embedding such as
            "X_tvn"; X then holds the embedding under the feature names given.

    Returns:
        ad.AnnData: Stamped object with like's obs_names and Metadata_ columns for those
            rows, the brieflow metadata in obs and the features, which to_tables returns.
    """
    added = [
        col
        for col in like.obs.columns
        if col not in like.uns["brieflow"]["metadata_cols"]
    ]
    obs = pd.concat(
        [
            _writable_obs(metadata).set_axis(like.obs_names[rows]),
            like.obs.iloc[rows][added],
        ],
        axis=1,
    )
    var_dtypes = features.dtypes.astype(str).to_numpy()
    if rep is None:
        var = like.var.loc[features.columns].copy()
        var["brieflow_dtype"] = var_dtypes
        adata = ad.AnnData(
            X=features.to_numpy(), obs=obs, var=var, uns=copy.deepcopy(dict(like.uns))
        )
    else:
        adata = mt.io.from_embedding(
            features.to_numpy(),
            obs=obs,
            resolution="object",
            feature_kind="embedding",
            var_names=features.columns,
        )
        adata.var["brieflow_dtype"] = var_dtypes
        adata.obsm[rep] = adata.X
    adata.uns["brieflow"] = _metadata_record(metadata)
    mt.io.validate(adata, raise_on_error=True)
    return adata


def combo_subset(
    adata: ad.AnnData,
    cell_class: str,
    plate_wells: list[tuple],
    channel_combo: str,
    compartment_combo: str,
    split_col: str,
    all_channels: list[str],
    all_compartments: list[str],
) -> ad.AnnData:
    """Select one combo's cells and features from the single-cell object.

    Args:
        adata (ad.AnnData): Single-cell object, in memory or backed.
        cell_class (str): Value of split_col to keep, or "all" for every cell.
        plate_wells (list[tuple]): (plate, well) pairs listed for the combo.
        channel_combo (str): "_"-joined channel names.
        compartment_combo (str): "-"-joined compartment names.
        split_col (str): obs column holding the cell class.
        all_channels (list[str]): Every phenotype channel name.
        all_compartments (list[str]): Every compartment that may prefix a feature.

    Returns:
        ad.AnnData: In-memory object with the combo's rows and features.
    """
    obs = adata.obs
    rows = pd.MultiIndex.from_arrays(
        [obs["plate"].astype(str), obs["well"].astype(str)]
    ).isin([(str(plate), str(well)) for plate, well in plate_wells])
    if cell_class != "all":
        rows &= (obs[split_col].astype(str) == str(cell_class)).to_numpy()

    columns = channel_combo_subset(
        pd.DataFrame(columns=adata.var_names),
        parse_channel_combo(channel_combo, all_channels),
        all_channels,
    )
    columns = compartment_combo_subset(
        columns, compartment_combo.split("-"), all_compartments
    ).columns

    subset = adata[rows, columns]
    return subset.to_memory() if adata.isbacked else subset.copy()


def _writable_obs(metadata: pd.DataFrame) -> pd.DataFrame:
    """A copy of metadata that h5ad can write: boolean columns with missing values as nullable booleans."""
    obs = metadata.copy()
    for col in obs.columns[obs.dtypes == object]:
        if pd.api.types.infer_dtype(obs[col], skipna=True) == "boolean":
            obs[col] = obs[col].astype("boolean")
    return obs


def _metadata_record(metadata: pd.DataFrame) -> dict:
    """What to_tables needs to recover metadata: its columns, in order, and their dtypes."""
    return {
        "metadata_cols": list(metadata.columns),
        "metadata_dtypes": metadata.dtypes.astype(str).tolist(),
    }
