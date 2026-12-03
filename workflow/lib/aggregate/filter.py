"""This module provides functions for filtering cell data during aggregation.

Available filters:
- filter_tables: Apply query_filter and perturbation_filter, then order the cells by well
- filter_by_well: Drop missing values, impute and drop intensity outliers with mantispy, within each well
- drop_wells_without_controls: Drop the wells with fewer than two control cells
- query_filter: Apply pandas query strings to filter cells
- perturbation_filter: Remove cells without perturbation assignments
- harmonize_pool_schema: Compute a consistent feature-column set for a pool of per-well parquets
- harmonize_cell_data: A filtered object's metadata, X and the same column set, with pool-level NaN columns dropped
"""

import anndata as ad
import mantispy as mt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lib.aggregate.anndata_io import to_metadata
from lib.aggregate.cell_data_utils import is_reserved_metadata_col

WELL_COLS = ["Metadata_Plate", "Metadata_Well"]


def filter_tables(
    metadata: pd.DataFrame,
    features: pd.DataFrame,
    wells: list[tuple] | None,
    filter_queries: list[str] | None,
    perturbation_name_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply query_filter and perturbation_filter, then order the cells by well as brieflow 1.5.2 pooled its per-well files.

    Args:
        metadata (pd.DataFrame): Cell metadata, row-aligned with features.
        features (pd.DataFrame): Cell features.
        wells (list[tuple] | None): (plate, well) pairs in pooling order; the cells keep their
            order within a well. None keeps the input order.
        filter_queries (list[str] | None): Query strings for query_filter.
        perturbation_name_col (str): Column for perturbation_filter.

    Returns:
        tuple: (metadata, features). Metadata has the dtypes a parquet round trip gives, as
            1.5.2's readers saw them.
    """
    metadata, features = query_filter(metadata, features, filter_queries)
    metadata, features = perturbation_filter(metadata, features, perturbation_name_col)
    if wells is not None:
        listed = pd.MultiIndex.from_tuples(
            list(dict.fromkeys(tuple(map(str, well)) for well in wells)),
            names=["plate", "well"],
        )
        position = listed.get_indexer(
            pd.MultiIndex.from_arrays(
                [metadata["plate"].astype(str), metadata["well"].astype(str)]
            )
        )
        if (position < 0).any():
            raise ValueError("Cells of wells that are not listed for this combo")
        order = np.argsort(position, kind="stable")
        metadata = metadata.iloc[order].reset_index(drop=True)
        features = features.iloc[order].reset_index(drop=True)
    # parquet stores an object column of booleans without missing values as bool
    metadata = pa.Table.from_pandas(metadata, preserve_index=False).to_pandas()
    return metadata, features


def filter_by_well(
    adata: ad.AnnData,
    drop_cols_threshold: float | None,
    drop_rows_threshold: float | None,
    impute: bool,
    channel_names: list[str],
    contamination: float,
) -> ad.AnnData:
    """Drop features and cells with missing values, impute the rest and drop intensity outliers, within each plate and well.

    Stops when no cells are left, as brieflow 1.5.2 wrote an empty well's file.

    Args:
        adata (ad.AnnData): Cells built by to_anndata, with Metadata_Plate and Metadata_Well.
        drop_cols_threshold (float | None): A feature missing in at least this fraction of
            some well's cells is dropped from every well. None keeps every feature.
        drop_rows_threshold (float | None): A cell missing at least this fraction of the
            features left is dropped. None keeps every cell.
        impute (bool): Fill the remaining missing values with mt.pp.impute's KNN, from the
            cells of the same well.
        channel_names (list[str]): Channels whose "_<channel>_mean" features mt.pp.outliers
            scores.
        contamination (float): Fraction of each well's cells mt.pp.outliers flags and filter
            drops; 0 skips the outlier filter.

    Returns:
        ad.AnnData: The cells kept, in input order, with the features kept. var gains
            "intensity_mean" and, with impute, "n_imputed"; obs gains "qc_outlier",
            "qc_outlier_score" and "qc_fail" unless the outlier filter is skipped.
    """
    if adata.n_obs == 0:
        print("WARNING: No cells to filter")
        return adata

    missing = np.isnan(adata.X)
    if missing.any():
        keep_features = np.ones(adata.n_vars, dtype=bool)
        if drop_cols_threshold is not None:
            well_missing = (
                pd.DataFrame(missing)
                .groupby([adata.obs[col].to_numpy() for col in WELL_COLS])
                .mean()
            )
            keep_features = ~(well_missing >= drop_cols_threshold).any().to_numpy()
            print(
                f"Dropping {int((~keep_features).sum())} features missing in "
                f"≥{drop_cols_threshold * 100}% of some well's cells"
            )
        keep_cells = np.ones(adata.n_obs, dtype=bool)
        if drop_rows_threshold is not None:
            keep_cells = missing[:, keep_features].mean(axis=1) < drop_rows_threshold
            print(
                f"Dropped {int((~keep_cells).sum())} cells with "
                f"≥{drop_rows_threshold * 100}% missing values"
            )
        adata = adata[keep_cells, keep_features].copy()
        if adata.n_obs == 0:
            print("WARNING: No cells after the missing-value filter")
            return adata
    del missing

    if impute:
        mt.pp.impute(adata, method="knn", n_neighbors=5, by=WELL_COLS)

    adata.var["intensity_mean"] = adata.var_names.str.endswith(
        tuple(f"_{channel}_mean" for channel in channel_names)
    )
    if contamination == 0:
        print("Contamination is 0, skipping intensity filtering")
        return adata
    mt.pp.outliers(
        adata,
        method="lof",
        contamination=contamination,
        key="intensity_mean",
        by=WELL_COLS,
    )
    print(f"Dropping {int(adata.obs['qc_outlier'].sum())} intensity outliers")
    return adata[~adata.obs["qc_outlier"].to_numpy()].copy()


def drop_wells_without_controls(adata: ad.AnnData, min_controls: int = 2) -> ad.AnnData:
    """Drop the wells with fewer than min_controls control cells, which cannot be scaled or aligned on their controls.

    Args:
        adata (ad.AnnData): Cells with Metadata_Plate, Metadata_Well and Metadata_Control_Type.
        min_controls (int): Control cells a well needs to be kept.

    Returns:
        ad.AnnData: The cells of the wells kept, in input order; adata itself when no well is
            dropped.

    Raises:
        ValueError: If every well of a non-empty adata is dropped.
    """
    obs = adata.obs
    wells = (
        obs["Metadata_Plate"].astype(str) + "_" + obs["Metadata_Well"].astype(str)
    ).to_numpy()
    controls = (
        pd.Series((obs["Metadata_Control_Type"] == "negcon").to_numpy())
        .groupby(wells, sort=False)
        .sum()
    )
    dropped = controls[controls < min_controls]
    if dropped.empty:
        return adata
    listing = ", ".join(f"{well} ({count})" for well, count in dropped.items())
    if len(dropped) == len(controls):
        raise ValueError(
            f"Every well has fewer than {min_controls} control cells: {listing}"
        )
    for well, count in dropped.items():
        print(
            f"WARNING: Dropping well {well}: {count} control cell(s), "
            f"fewer than the {min_controls} scaling and alignment need"
        )
    return adata[~np.isin(wells, dropped.index)].copy()


def harmonize_cell_data(
    adata: ad.AnnData,
    metadata_cols: list[str],
    drop_cols_threshold: float | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Split a filtered object into its metadata and the feature columns every cell is scored on.

    Every well of a filtered object has the same columns, so none is lost to a schema mismatch.

    Args:
        adata (ad.AnnData): Cells written by filter.
        metadata_cols (list[str]): canonical metadata column names.
        drop_cols_threshold (float | None): pool-level NaN proportion threshold
            above which a feature column is dropped. None disables this step.

    Returns:
        tuple: (metadata, X, kept_metadata_cols, feature_cols).
            metadata: to_metadata's table of adata.
            X: adata.X as an array.
            kept_metadata_cols, feature_cols: the columns harmonize_pool_schema would keep,
            less the features at or above drop_cols_threshold.

    Raises:
        ValueError: If a metadata column of adata is not in metadata_cols.
    """
    metadata = to_metadata(adata)
    X = np.asarray(adata.X)
    kept_metadata_cols, feature_cols = _pool_columns(
        [*metadata.columns, *adata.var_names], metadata_cols
    )
    unlisted = [col for col in feature_cols if col not in adata.var_names]
    if unlisted:
        raise ValueError(f"Metadata columns missing from metadata_cols_fp: {unlisted}")

    if drop_cols_threshold is not None and feature_cols and adata.n_obs > 0:
        nulls = np.isnan(X).sum(axis=0)[adata.var_names.get_indexer(feature_cols)]
        threshold_dropped = [
            col
            for col, null_count in zip(feature_cols, nulls, strict=True)
            if null_count / adata.n_obs >= drop_cols_threshold
        ]
        if threshold_dropped:
            print(
                f"[pool] dropping {len(threshold_dropped)} column(s) with pool-level "
                f"NaN proportion >= {drop_cols_threshold * 100:.1f}%: "
                f"{', '.join(threshold_dropped[:10])}"
                f"{', ...' if len(threshold_dropped) > 10 else ''}"
            )
            feature_cols = [c for c in feature_cols if c not in threshold_dropped]

    return metadata, X, kept_metadata_cols, feature_cols


def harmonize_pool_schema(
    paths: list[str],
    metadata_cols: list[str],
) -> tuple[list[str], list[str]]:
    """Compute a consistent (metadata, feature) column set for a multi-file pool.

    When per-well files diverge — e.g. a well whose files lack some columns — naive
    pool reads via pyarrow's dataset union produce NaN blocks that break
    downstream operations (PCA, center-scale). This helper produces a single
    harmonized column set to use across every scan of the pool: the schema
    intersection across `paths`. Columns present in some but not all files are
    "lost to per-well schema mismatch" (typically driven by class-composition
    differences across wells) and logged per-file.

    Args:
        paths (list[str]): parquet file paths forming the pool.
        metadata_cols (list[str]): canonical metadata column names. Only those
            present in every file are returned.

    Returns:
        tuple:
            kept_metadata_cols (list[str]) — the surviving `metadata_cols`, plus any
                reserved metadata columns (see is_reserved_metadata_col) found in the
                intersection but absent from `metadata_cols`,
            kept_feature_cols (list[str]).
    """
    if not paths:
        return [], []

    per_file_schemas = {p: set(pq.read_schema(p).names) for p in paths}
    union_cols = set().union(*per_file_schemas.values())
    intersection_cols = set.intersection(*per_file_schemas.values())
    schema_mismatch = {
        p: sorted(union_cols - cols)
        for p, cols in per_file_schemas.items()
        if union_cols - cols
    }

    if schema_mismatch:
        total_lost = len(union_cols - intersection_cols)
        print(
            f"[pool] dropping {total_lost} column(s) present in some but not all "
            f"of {len(paths)} input files (per-file missingness — typically driven "
            f"by class composition differences across wells):"
        )
        for p, missing in schema_mismatch.items():
            preview = ", ".join(missing[:5]) + (
                f", ...(+{len(missing) - 5} more)" if len(missing) > 5 else ""
            )
            print(f"  {p.split('/')[-1]}: missing {len(missing)} col(s): {preview}")

    return _pool_columns(intersection_cols, metadata_cols)


def query_filter(metadata, features, queries):
    """Sequentially apply a list of query strings to filter metadata and features DataFrames.

    Example: queries=["mapped_single_gene == False", "cell_quality_score > 0.8"] filters for unmapped single-gene cells with high quality.

    Args:
        metadata: The input metadata DataFrame.
        features: The input features DataFrame.
        queries: List of query strings to apply using DataFrame.query().

    Returns:
        A tuple of (filtered_metadata, filtered_features).
    """
    if queries is None:
        return metadata, features

    for q in queries:
        before = len(metadata)
        # Apply query filter to metadata
        metadata_filtered = metadata.query(q)
        # Filter features to match metadata indices
        features_filtered = features.loc[metadata_filtered.index]
        after = len(metadata_filtered)
        print(f"Query '{q}' filtered out {before - after} cells")
        metadata, features = metadata_filtered, features_filtered

    return metadata.reset_index(drop=True), features.reset_index(drop=True)


def perturbation_filter(
    metadata,
    features,
    perturbation_name_col,
):
    """Clean cell data by removing cells without perturbation assignments.

    Args:
        metadata: DataFrame containing metadata.
        features: DataFrame containing features.
        perturbation_name_col: Column name in metadata containing perturbation assignments.

    Returns:
        tuple: (filtered_metadata, filtered_features)
    """
    # Get indices of cells with perturbation assignments
    valid_indices = metadata[metadata[perturbation_name_col].notna()].index

    # Filter both metadata and features
    filtered_metadata = metadata.loc[valid_indices]
    filtered_features = features.loc[valid_indices]

    print(f"Found {len(filtered_metadata)} cells with assigned perturbations")

    return filtered_metadata.reset_index(drop=True), filtered_features.reset_index(
        drop=True
    )


def _pool_columns(columns, metadata_cols):
    """Split a pool's columns as harmonize_pool_schema does.

    Metadata keeps the caller's order, followed by reserved metadata columns sorted; the
    features are sorted, for determinism.
    """
    columns = set(columns)
    kept_metadata_cols = [c for c in metadata_cols if c in columns]
    reserved_metadata_cols = sorted(
        c
        for c in columns
        if c not in set(metadata_cols) and is_reserved_metadata_col(c)
    )
    kept_metadata_cols = kept_metadata_cols + reserved_metadata_cols
    kept_feature_cols = sorted(c for c in columns if c not in set(kept_metadata_cols))
    return kept_metadata_cols, kept_feature_cols
