import math
import gc
import warnings

import mantispy as mt
import pandas as pd
from sklearn.decomposition import PCA
import numpy as np

from lib.aggregate.anndata_io import from_tables, to_cell_data
from lib.aggregate.cell_data_utils import load_metadata_cols, split_cell_data
from lib.aggregate.align import (
    prepare_alignment_data,
    centerscale_by_batch,
    tvn_on_controls,
)
from lib.aggregate.filter import harmonize_cell_data
from lib.aggregate.perturbation_score import perturbation_score

warnings.filterwarnings(
    "ignore", category=UserWarning, module="sklearn.feature_selection"
)
warnings.filterwarnings(
    "ignore", category=RuntimeWarning, module="sklearn.feature_selection"
)
np.random.seed(0)

# Validate required params
for _param_name in ["metadata_cols_fp", "perturbation_name_col", "control_key"]:
    if getattr(snakemake.params, _param_name, None) is None:
        raise ValueError(f"Required config parameter '{_param_name}' is not set")

## Step 1: Create PCA transformation
PCA_SUBSET = 100000

# Load the filtered cells
filtered = mt.io.read(snakemake.input[0])

if filtered.n_obs == 0:
    print("WARNING: No cells in input, writing empty output")
    mt.io.write(filtered, snakemake.output[0])
    exit(0)

cell_data = to_cell_data(filtered)
filtered.X = None
total_rows = len(cell_data)
print(f"Number of rows across all wells: {total_rows}")

# Choose random row indices
n_sample = min(PCA_SUBSET, total_rows)
random_indices = np.random.choice(total_rows, size=n_sample, replace=False)
random_indices.sort()

# load sample df as pandas dataframe
use_classifier = snakemake.params.use_classifier
metadata_cols = load_metadata_cols(snakemake.params.metadata_cols_fp, use_classifier)

# Harmonize the pool's column set once (drop partial cols, apply pool-level drop_cols_threshold).
kept_metadata_cols, kept_feature_cols, _pool_report = harmonize_cell_data(
    cell_data,
    metadata_cols,
    filtered.uns["brieflow"].get("dropped_by_well", {}),
    drop_cols_threshold=snakemake.params.get("drop_cols_threshold"),
)
scan_cols = cell_data.columns.get_indexer(kept_metadata_cols + kept_feature_cols)
if (scan_cols < 0).any():
    raise KeyError("harmonized columns missing from the filtered cells")

# load sample df
sample_df = cell_data.iloc[random_indices, scan_cols]
sample_df.index = pd.RangeIndex(len(sample_df))

# Drop rows with residual NaN so the PCA training sample is clean.
_sample_pre = len(sample_df)
sample_df = sample_df.dropna(subset=kept_feature_cols).reset_index(drop=True)
if len(sample_df) < _sample_pre:
    print(
        f"[pool] dropped {_sample_pre - len(sample_df)} PCA-sample rows with residual NaN"
    )
metadata, features = split_cell_data(sample_df, metadata_cols)
metadata, features = prepare_alignment_data(
    metadata,
    features,
    snakemake.params.batch_cols,
    snakemake.params.perturbation_name_col,
    snakemake.params.control_key,
    snakemake.params.perturbation_id_col,
)
pca = PCA(n_components=snakemake.params.variance_or_ncomp).fit(
    centerscale_by_batch(features, metadata, "batch_values")
)

## Step 2: Batched alignment

# Determine subset indices
num_align_batches = snakemake.params.num_align_batches
all_indices = np.random.permutation(total_rows)
chunk_size = math.ceil(total_rows / num_align_batches)
subset_indices = [
    all_indices[i * chunk_size : (i + 1) * chunk_size] for i in range(num_align_batches)
]

# Process each batch
aligned_rows, aligned_metadata, aligned_features = [], [], []
for i, indices in enumerate(subset_indices):
    print(f"Processing subset {i + 1}/{num_align_batches} with {len(indices)} cells")

    subset_df = cell_data.iloc[indices, scan_cols]
    subset_df.index = pd.RangeIndex(len(subset_df))
    # Drop any residual per-row NaN.
    _pre = len(subset_df)
    complete = subset_df[kept_feature_cols].notna().all(axis=1).to_numpy()
    subset_df = subset_df[complete].reset_index(drop=True)
    if len(subset_df) < _pre:
        print(
            f"[pool] dropped {_pre - len(subset_df)} rows with residual NaN "
            f"from batch {i + 1}"
        )

    # CALCULATE PERTURBATION SCORE
    subset_df["perturbation_score"] = np.nan
    subset_df["perturbation_auc"] = np.nan
    # 1.5.2 extended metadata_cols in every batch, duplicating these columns from batch 2 on
    if "perturbation_score" not in metadata_cols:
        metadata_cols += ["perturbation_score", "perturbation_auc"]
    if not snakemake.params.skip_perturbation_score:
        perturbation_score(
            subset_df,
            metadata_cols,
            snakemake.params.perturbation_name_col,
            snakemake.params.control_key,
            perturbation_id_col=snakemake.params.perturbation_id_col,
            control_name_col=snakemake.params.get("control_name_col"),
            batch_cols=snakemake.params.batch_cols,
        )

    metadata, features = split_cell_data(subset_df, metadata_cols, float32=True)
    del subset_df
    gc.collect()

    metadata, features = prepare_alignment_data(
        metadata,
        features,
        snakemake.params.batch_cols,
        snakemake.params.perturbation_name_col,
        snakemake.params.control_key,
        snakemake.params.perturbation_id_col,
    )

    features = centerscale_by_batch(features, metadata, "batch_values")

    features = pca.transform(features)

    # per-batch TVN needs many controls per batch; False fits one TVN on pooled controls
    tvn_batch_col = "batch_values" if snakemake.params.tvn_batch_correction else None

    features = tvn_on_controls(
        features,
        metadata,
        snakemake.params.perturbation_name_col,
        snakemake.params.control_key,
        tvn_batch_col,
        control_col=snakemake.params.control_name_col,
    )

    feature_columns = [f"PC_{j}" for j in range(features.shape[1])]
    # 1.5.2's parquet writer refused a batch whose TVN kept a different number of components
    if aligned_features and len(feature_columns) != aligned_features[0].shape[1]:
        raise ValueError(
            f"TVN kept {len(feature_columns)} components in batch {i + 1} and "
            f"{aligned_features[0].shape[1]} in batch 1"
        )
    aligned_rows.append(indices[complete])
    aligned_metadata.append(metadata.reset_index(drop=True))
    aligned_features.append(pd.DataFrame(features, columns=feature_columns))
    del features
    gc.collect()

# Save the aligned cells, the TVN embedding in obsm["X_tvn"]
aligned = from_tables(
    filtered,
    np.concatenate(aligned_rows),
    pd.concat(aligned_metadata, ignore_index=True),
    pd.concat(aligned_features, ignore_index=True),
    rep="X_tvn",
)
mt.io.write(aligned, snakemake.output[0])
