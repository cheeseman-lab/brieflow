"""This module provides functions for filtering cell data during aggregation.

Available filters:
- filter_by_well: Apply the four filters below to each well's cells on their own, then stack the wells
- query_filter: Apply pandas query strings to filter cells
- perturbation_filter: Remove cells without perturbation assignments
- missing_values_filter: Handle missing values through dropping or imputation
- intensity_filter: Remove outliers based on channel intensities using LocalOutlierFactor
- harmonize_pool_schema: Compute a consistent feature-column set for a pool of per-well parquets
- harmonize_cell_data: The same column set for a filtered object read as one table
"""

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.impute import KNNImputer
from sklearn.neighbors import LocalOutlierFactor

from lib.aggregate.cell_data_utils import is_reserved_metadata_col, stack_tables
from lib.shared.parquet_io import pool_dataset


def filter_by_well(
    metadata: pd.DataFrame,
    features: pd.DataFrame,
    batch_cols: list[str],
    wells: list[tuple] | None = None,
    **filter_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]], dict[str, dict]]:
    """Filter each well's cells on their own, as brieflow 1.5.2 filtered each well's file, then stack the wells.

    Args:
        metadata (pd.DataFrame): Cell metadata, row-aligned with features.
        features (pd.DataFrame): Cell features.
        batch_cols (list[str]): Columns whose values name one well.
        wells (list[tuple] | None): The wells to stack, as batch_cols values, in the order
            1.5.2 pooled their files; a listed well without cells adds an empty table, as
            1.5.2 wrote one. None stacks the wells present, in order of appearance.
        **filter_kwargs: filter_queries, perturbation_name_col, drop_cols_threshold,
            drop_rows_threshold, impute, channel_names and contamination, as filter_well takes them.

    Returns:
        tuple: (metadata, features, dropped_by_well, empty_wells). The wells are stacked in
            that order as stack_tables stacks per-well tables: features hold every column some
            well kept, missing in the rows of a well that dropped it. Metadata has the dtypes a
            parquet round trip of each well's table gives, as 1.5.2's readers saw them.
            dropped_by_well maps each well with cells left ("_"-joined batch_cols values) to
            the stacked features it dropped, when it dropped any. empty_wells maps each well
            left without cells to the "columns" and "dtypes" of the empty file 1.5.2 wrote.
    """
    positions = {
        tuple(map(str, well if isinstance(well, tuple) else (well,))): rows
        for well, rows in metadata.groupby(batch_cols, sort=False).indices.items()
    }
    if wells is None:
        wells = sorted(positions, key=lambda well: positions[well][0])
    wells = list(dict.fromkeys(tuple(map(str, well)) for well in wells))

    well_names, well_metadata, well_features = [], [], []
    for well in wells:
        well_name = "_".join(well)
        print(f"Filtering well {well_name}")
        rows = positions.get(well, [])
        metadata_well, features_well = filter_well(
            metadata.iloc[rows].reset_index(drop=True),
            features.iloc[rows].reset_index(drop=True),
            **filter_kwargs,
        )
        # parquet stores an object column of booleans without missing values as bool
        metadata_well = pa.Table.from_pandas(
            metadata_well, preserve_index=False
        ).to_pandas()
        well_names.append(well_name)
        well_metadata.append(metadata_well)
        well_features.append(features_well)

    if not well_metadata:
        return metadata.iloc[:0], features.iloc[:0], {}, {}
    features = stack_tables(well_features)
    dropped_by_well, empty_wells = {}, {}
    for well_name, metadata_well, features_well in zip(
        well_names, well_metadata, well_features
    ):
        if len(metadata_well) == 0:
            dtypes = pd.concat([metadata_well.dtypes, features_well.dtypes])
            empty_wells[well_name] = {
                "columns": list(dtypes.index),
                "dtypes": dtypes.astype(str).tolist(),
            }
            continue
        dropped = [col for col in features.columns if col not in features_well.columns]
        if dropped:
            dropped_by_well[well_name] = dropped
    return stack_tables(well_metadata), features, dropped_by_well, empty_wells


def filter_well(
    metadata,
    features,
    filter_queries,
    perturbation_name_col,
    drop_cols_threshold,
    drop_rows_threshold,
    impute,
    channel_names,
    contamination,
):
    """Apply query_filter, perturbation_filter, missing_values_filter and intensity_filter to one well.

    Stops at the first filter that leaves no cells and returns the empty tables as they are then,
    as brieflow 1.5.2 wrote an empty well's file.

    Args:
        metadata: The well's metadata DataFrame.
        features: The well's features DataFrame.
        filter_queries: Query strings for query_filter.
        perturbation_name_col: Column for perturbation_filter.
        drop_cols_threshold: Passed to missing_values_filter.
        drop_rows_threshold: Passed to missing_values_filter.
        impute: Passed to missing_values_filter.
        channel_names: Channels for intensity_filter.
        contamination: Passed to intensity_filter.

    Returns:
        tuple: (filtered_metadata, filtered_features)
    """
    metadata, features = query_filter(metadata, features, filter_queries)
    if len(metadata) == 0:
        print("WARNING: No cells after query_filter")
        return metadata, features

    metadata, features = perturbation_filter(metadata, features, perturbation_name_col)
    if len(metadata) == 0:
        print("WARNING: No cells after perturbation_filter")
        return metadata, features

    metadata, features = missing_values_filter(
        metadata,
        features,
        drop_cols_threshold=drop_cols_threshold,
        drop_rows_threshold=drop_rows_threshold,
        impute=impute,
    )
    if len(metadata) == 0:
        print("WARNING: No cells after missing_values_filter")
        return metadata, features

    return intensity_filter(metadata, features, channel_names, contamination)


def harmonize_cell_data(
    cell_data: pd.DataFrame,
    metadata_cols: list[str],
    dropped_by_well: dict,
    drop_cols_threshold: float | None = None,
) -> tuple[list[str], list[str], dict]:
    """harmonize_pool_schema for a filtered object read as one table.

    The pool is every well with cells; a well's table holds every column except the features
    it dropped, so the columns every well has are those no well dropped.

    Args:
        cell_data (pd.DataFrame): The filtered cells as one table (to_cell_data).
        metadata_cols (list[str]): canonical metadata column names.
        dropped_by_well (dict): Features each well with cells dropped, as filter_by_well returns.
        drop_cols_threshold (float | None): pool-level NaN proportion threshold
            above which a feature column is dropped. None disables this step.

    Returns:
        tuple: kept_metadata_cols, kept_feature_cols and a report with the keys
            "schema_mismatch" and "threshold_dropped", as harmonize_pool_schema returns them.
    """
    schema_mismatch = {
        well: sorted(dropped)
        for well, dropped in dropped_by_well.items()
        if len(dropped)
    }
    partial_cols = set().union(*schema_mismatch.values())
    if partial_cols:
        print(
            f"[pool] dropping {len(partial_cols)} column(s) present in some but not all "
            f"of the wells (per-well missingness):"
        )
        for well, missing in schema_mismatch.items():
            print(f"  {well}: missing {len(missing)} col(s): {', '.join(missing[:5])}")

    kept_metadata_cols, kept_feature_cols = _pool_columns(
        [col for col in cell_data.columns if col not in partial_cols], metadata_cols
    )

    threshold_dropped = []
    if drop_cols_threshold is not None and kept_feature_cols and len(cell_data) > 0:
        nulls = cell_data[kept_feature_cols].isna().sum()
        threshold_dropped = [
            col
            for col in kept_feature_cols
            if nulls[col] / len(cell_data) >= drop_cols_threshold
        ]
        if threshold_dropped:
            print(
                f"[pool] dropping {len(threshold_dropped)} column(s) with pool-level "
                f"NaN proportion >= {drop_cols_threshold * 100:.1f}%: "
                f"{', '.join(threshold_dropped[:10])}"
                f"{', ...' if len(threshold_dropped) > 10 else ''}"
            )
            kept_feature_cols = [
                c for c in kept_feature_cols if c not in threshold_dropped
            ]

    return (
        kept_metadata_cols,
        kept_feature_cols,
        {"schema_mismatch": schema_mismatch, "threshold_dropped": threshold_dropped},
    )


def harmonize_pool_schema(
    paths: list[str],
    metadata_cols: list[str],
    drop_cols_threshold: float | None = None,
) -> tuple[list[str], list[str], dict]:
    """Compute a consistent (metadata, feature) column set for a multi-file pool.

    When per-well filter decisions diverge — e.g. missing_values_filter drops
    different columns in different wells because class composition varies — naive
    pool reads via pyarrow's dataset union produce NaN blocks that break
    downstream operations (PCA, center-scale). This helper produces a single
    harmonized column set to use across every scan of the pool, matching the
    drop-column convention from missing_values_filter.

    Steps:
      1. Schema intersection across `paths`. Columns present in some but not all
         files are "lost to per-well schema mismatch" (typically driven by
         class-composition differences across wells) and logged per-file.
      2. If `drop_cols_threshold` is provided, scan the intersected pool once and
         drop any feature column whose pool-level NaN proportion is >= threshold.
         Uses the same comparison as missing_values_filter.
    Row-level NaN cleanup (drop_rows_threshold, impute) is intentionally
    deferred to the caller so it can be applied on each working subset.

    Args:
        paths (list[str]): parquet file paths forming the pool.
        metadata_cols (list[str]): canonical metadata column names. Only those
            present in every file are returned.
        drop_cols_threshold (float | None): pool-level NaN proportion threshold
            above which a feature column is dropped. None disables this step.

    Returns:
        tuple:
            kept_metadata_cols (list[str]) — the surviving `metadata_cols`, plus any
                reserved metadata columns (see is_reserved_metadata_col) found in the
                intersection but absent from `metadata_cols`,
            kept_feature_cols (list[str]),
            report (dict) — keys: "schema_mismatch" (dict file -> missing cols),
                                  "threshold_dropped" (list of col names).
    """
    if not paths:
        return [], [], {"schema_mismatch": {}, "threshold_dropped": []}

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

    kept_metadata_cols, kept_feature_cols = _pool_columns(
        intersection_cols, metadata_cols
    )

    threshold_dropped = []
    if drop_cols_threshold is not None and kept_feature_cols:
        # Unify the files' schemas permissively so pyarrow casts each file to it.
        pool = pool_dataset(paths).to_table(columns=kept_feature_cols)
        # Compute pool-level NaN proportion per column without materializing full pandas.
        total_rows = pool.num_rows
        if total_rows > 0:
            for col_name in list(kept_feature_cols):
                nulls = pool.column(col_name).null_count
                if nulls / total_rows >= drop_cols_threshold:
                    threshold_dropped.append(col_name)
        if threshold_dropped:
            print(
                f"[pool] dropping {len(threshold_dropped)} column(s) with pool-level "
                f"NaN proportion >= {drop_cols_threshold * 100:.1f}%: "
                f"{', '.join(threshold_dropped[:10])}"
                f"{', ...' if len(threshold_dropped) > 10 else ''}"
            )
            kept_feature_cols = [
                c for c in kept_feature_cols if c not in threshold_dropped
            ]

    return (
        kept_metadata_cols,
        kept_feature_cols,
        {
            "schema_mismatch": schema_mismatch,
            "threshold_dropped": threshold_dropped,
        },
    )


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


def missing_values_filter(
    metadata,
    features,
    drop_cols_threshold=None,
    drop_rows_threshold=None,
    impute=False,
    batch_size=1000,
    sample_size=10000,
):
    """Filter cell data by handling missing values through dropping or batched imputation.

    Args:
        metadata (pd.DataFrame): DataFrame containing metadata.
        features (pd.DataFrame): DataFrame containing features.
        drop_cols_threshold (float, optional): If provided, drops columns with NaN proportion >= threshold.
                                              Range: 0.0-1.0. Defaults to None.
        drop_rows_threshold (float, optional): If provided, drops rows with NaN proportion >= threshold.
                                              Range: 0.0-1.0. Defaults to None.
        impute (bool): Whether to impute remaining missing values after dropping. Defaults to False.
        batch_size (int): Number of NA rows to process in each batch. Defaults to 1000.
        sample_size (int): Number of non-NA rows to sample for each batch. Defaults to 10000.

    Returns:
        tuple: (filtered_metadata, filtered_features)
    """
    # Get columns with missing values
    cols_with_na = features.columns[features.isna().any()].tolist()

    if not cols_with_na:
        return metadata, features

    # Handle column dropping based on threshold
    if drop_cols_threshold is not None:
        # Calculate proportion of NaN values in each column
        na_proportions = features.isna().mean()

        # Identify columns to drop based on threshold
        cols_to_drop = na_proportions[
            na_proportions >= drop_cols_threshold
        ].index.tolist()

        if cols_to_drop:
            print(
                f"Dropping {len(cols_to_drop)} columns with ≥{drop_cols_threshold * 100}% missing values"
            )
            features.drop(columns=cols_to_drop, inplace=True)

    # Handle row dropping based on threshold
    if drop_rows_threshold is not None:
        # Calculate proportion of NaN values in each row
        row_na_proportions = features.isna().sum(axis=1) / features.shape[1]

        # Identify rows to keep (inverse of rows to drop)
        rows_to_keep = row_na_proportions < drop_rows_threshold

        original_row_count = features.shape[0]
        features = features.loc[rows_to_keep]
        metadata = metadata.loc[rows_to_keep]

        print(
            f"Dropped {original_row_count - features.shape[0]} rows with ≥{drop_rows_threshold * 100}% missing values"
        )

    # Impute remaining missing values if requested
    if impute:
        # Get updated list of columns with missing values
        remaining_cols_with_na = features.columns[features.isna().any()].tolist()

        if remaining_cols_with_na:
            print(
                f"Imputing {len(remaining_cols_with_na)} columns with remaining missing values using batched KNN"
            )

            # Cast integer columns to float64 before imputation (KNNImputer returns float64)
            for col in remaining_cols_with_na:
                if pd.api.types.is_integer_dtype(features[col]):
                    features[col] = features[col].astype("float64")

            # Use positional (iloc) indexing throughout since features.index may have duplicate labels.
            has_na_mask = features[remaining_cols_with_na].isna().any(axis=1).to_numpy()
            na_positions = np.flatnonzero(has_na_mask)
            non_na_positions = np.flatnonzero(~has_na_mask)
            col_positions = [
                features.columns.get_loc(c) for c in remaining_cols_with_na
            ]

            np.random.seed(42)
            for i in range(0, len(na_positions), batch_size):
                batch_pos = na_positions[i : i + batch_size]
                print(
                    f"Imputing for batch {i // batch_size + 1} with {len(batch_pos)} NA rows"
                )

                sampled_non_na_pos = np.random.choice(
                    non_na_positions,
                    size=min(sample_size, len(non_na_positions)),
                    replace=False,
                )
                combined_pos = np.concatenate([batch_pos, sampled_non_na_pos])

                imputer = KNNImputer(n_neighbors=5)
                imputed_values = imputer.fit_transform(
                    features.iloc[combined_pos, col_positions].to_numpy()
                )

                features.iloc[batch_pos, col_positions] = imputed_values[
                    : len(batch_pos)
                ]

    return metadata, features


def intensity_filter(
    metadata, features, channel_names=None, contamination=0.01
) -> pd.DataFrame:
    """Uses LocalOutlierFactor to filter outliers by channel intensities.

    Derived from Recursion's EFAAR pipeline: https://github.com/recursionpharma/EFAAR_benchmarking/blob/60df3eb267de3ba13b95f720b2a68c85f6b63d14/efaar_benchmarking/efaar.py#L295

    Args:
        metadata (pd.DataFrame): DataFrame containing metadata.
        features (pd.DataFrame): DataFrame containing features.
        channel_names (list[str], optional): A list of channel names to use for intensity filtering. Defaults to None.
        contamination (float, optional): The proportion of outliers to expect. Defaults to 0.01.

    Returns:
        tuple: (filtered_metadata, filtered_features) DataFrames with outliers removed.
    """
    # Handle contamination parameter validation
    if contamination < 0 or contamination >= 0.5:
        raise ValueError(
            "Contamination must be between 0 (inclusive) and 0.5 (exclusive)"
        )

    if contamination == 0:
        print("Contamination is 0, skipping intensity filtering")
        return metadata, features

    if len(metadata) == 0:
        print("No cells to filter, skipping intensity filtering")
        return metadata, features

    # Identify feature cols
    feature_cols = features.columns.tolist()

    # Determine intensity columns
    intensity_cols = [
        col
        for col in feature_cols
        if any(col.endswith(f"_{channel}_mean") for channel in channel_names)
    ]

    # Fit LocalOutlierFactor to intensity cols and get mask
    mask = LocalOutlierFactor(
        contamination=contamination,
        n_jobs=-1,
    ).fit_predict(features[intensity_cols])

    # Return filtered cell data
    return metadata[mask == 1].reset_index(drop=True), features[mask == 1].reset_index(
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
