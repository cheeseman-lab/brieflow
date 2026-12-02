"""Convert brieflow's single-cell tables to and from mantispy AnnData objects.

The single-cell object keeps brieflow's feature names as var_names and every brieflow
metadata column in obs under its own name, next to the Metadata_ columns mantispy reads.
"""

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
)


def to_anndata(
    metadata: pd.DataFrame,
    features: pd.DataFrame,
    perturbation_name_col: str,
    perturbation_id_col: str | None,
    control_key: str,
    batch_cols: list[str],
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

    Returns:
        ad.AnnData: Cells ordered by plate, well, then input order, X the features as float64,
            obs every metadata column plus Metadata_Plate, Metadata_Well, Metadata_Gene,
            Metadata_sgRNA, Metadata_Control_Type, Metadata_Control, Metadata_Batch and
            Metadata_Label, stamped at object resolution with feature_kind "measurement".
    """
    order = plate_well_order(metadata)
    metadata = metadata.iloc[order].reset_index(drop=True)
    features = features.iloc[order].reset_index(drop=True)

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

    obs = metadata.copy()
    # h5ad writes a boolean column with missing values only as pandas' nullable boolean
    for col in obs.columns[obs.dtypes == object]:
        if pd.api.types.infer_dtype(obs[col], skipna=True) == "boolean":
            obs[col] = obs[col].astype("boolean")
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
    adata = ad.AnnData(X=features.to_numpy(dtype=np.float64), obs=obs, var=var)
    # merge can match several SBS reads to one phenotype cell; those rows get suffixed names
    adata.obs_names_make_unique()
    adata.uns["brieflow"] = {
        "metadata_cols": list(metadata.columns),
        "metadata_dtypes": metadata.dtypes.astype(str).tolist(),
    }
    mt.io.stamp(
        adata, resolution="object", feature_kind="measurement", object_type="cell"
    )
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


def plate_well_order(metadata: pd.DataFrame) -> np.ndarray:
    """Positions that sort rows by plate, then well (A2 before A10), keeping input order within a well."""
    wells = metadata["well"].astype(str)
    parts = wells.str.extract(r"^([A-Za-z]*)(\d*)$")
    keys = pd.DataFrame(
        {
            "plate": metadata["plate"].to_numpy(),
            "row": parts[0].fillna(wells).to_numpy(),
            "number": pd.to_numeric(parts[1], errors="coerce").fillna(-1).to_numpy(),
        }
    )
    return keys.sort_values(["plate", "row", "number"], kind="stable").index.to_numpy()
