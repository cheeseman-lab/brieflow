import mantispy as mt
import pandas as pd

from lib.aggregate.anndata_io import to_anndata
from lib.aggregate.cell_classification import CellClassifier, classify_and_threshold
from lib.aggregate.cell_data_utils import (
    join_well_annotations,
    load_metadata_cols,
    split_cell_data,
)
from lib.aggregate.filter import harmonize_pool_schema
from lib.shared.parquet_io import read_parquet

# Validate required params
for _param_name in ["metadata_cols_fp", "perturbation_name_col", "control_key"]:
    if getattr(snakemake.params, _param_name, None) is None:
        raise ValueError(f"Required config parameter '{_param_name}' is not set")

metadata_cols = load_metadata_cols(snakemake.params.metadata_cols_fp)

# Keep the columns every well has, so the wells stack into one matrix
cell_data_paths = list(snakemake.input)
kept_metadata_cols, kept_feature_cols, _pool_report = harmonize_pool_schema(
    cell_data_paths, metadata_cols
)
kept_cols = set(kept_metadata_cols + kept_feature_cols)

classifier_path = snakemake.params.classifier_path
classifier = CellClassifier.load(classifier_path)
if classifier is None:
    print("No classifier specified - skipping cell classification")

# Classify one well at a time in plate, well order, as 1.5.2 did; the wells are then stacked in memory
well_metadata, well_features = [], []
for cell_data_path in cell_data_paths:
    cell_data = read_parquet(cell_data_path)
    cell_data = cell_data[[col for col in cell_data.columns if col in kept_cols]]
    metadata, features = split_cell_data(cell_data, metadata_cols)
    del cell_data

    # join per-well annotations so they are available to split and group
    if snakemake.params.well_annotations_fp is not None:
        metadata = join_well_annotations(metadata, snakemake.params.well_annotations_fp)

    if classifier is not None:
        print(f"Applying cell classification to {cell_data_path}...")
        metadata, features = classify_and_threshold(
            metadata,
            features,
            classifier,
            snakemake.params.class_title,
            snakemake.params.class_mapping,
            snakemake.params.confidence_thresholds,
        )

    well_metadata.append(metadata)
    well_features.append(features)

metadata = pd.concat(well_metadata, ignore_index=True)
features = pd.concat(well_features, ignore_index=True)
del well_metadata, well_features

adata = to_anndata(
    metadata,
    features,
    snakemake.params.perturbation_name_col,
    snakemake.params.perturbation_id_col,
    snakemake.params.control_key,
    snakemake.params.batch_cols,
)
del metadata, features
print(f"Single-cell object: {adata.n_obs} cells x {adata.n_vars} features")
mt.io.write(adata, snakemake.output[0])
