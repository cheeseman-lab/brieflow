import mantispy as mt
import pandas as pd

from lib.aggregate.anndata_io import to_cell_data
from lib.aggregate.cell_data_utils import load_metadata_cols, split_cell_data
from lib.aggregate.aggregate import aggregate

# Validate required params
for _param_name in ["metadata_cols_fp", "perturbation_name_col"]:
    if getattr(snakemake.params, _param_name, None) is None:
        raise ValueError(f"Required config parameter '{_param_name}' is not set")

# Load the aligned cells, the TVN embedding as features
print("Loading cell data")
aligned = mt.io.read(snakemake.input[0])

# Handle empty input gracefully
if aligned.n_obs == 0:
    print("WARNING: No cells in input, writing empty output")
    pd.DataFrame().to_csv(snakemake.output[0], sep="\t", index=False)
    exit(0)

cell_data = to_cell_data(aligned, rep="X_tvn")
del aligned
print(f"Shape of input data: {cell_data.shape}")

# Split aligned data into features and metadata
use_classifier = snakemake.params.use_classifier
metadata_cols = load_metadata_cols(
    snakemake.params.metadata_cols_fp, include_classification_cols=use_classifier
) + ["perturbation_score", "perturbation_auc", "batch_values"]
metadata, tvn_normalized = split_cell_data(cell_data, metadata_cols)
tvn_normalized = tvn_normalized.to_numpy()
del cell_data

# Carry the control/gene name column through when it differs from the aggregation ID.
pert_col = snakemake.params.perturbation_name_col
control_name_col = snakemake.params.get("control_name_col")
carry_cols = None
if (
    control_name_col
    and control_name_col != pert_col
    and control_name_col in metadata.columns
):
    carry_cols = [control_name_col]

# Aggregate
aggregated_embeddings, aggregated_metadata = aggregate(
    tvn_normalized,
    metadata,
    pert_col,
    group_cols=snakemake.params.group_cols,
    method=snakemake.params.agg_method,
    ps_probability_threshold=snakemake.params.ps_probability_threshold,
    ps_percentile_threshold=snakemake.params.ps_percentile_threshold,
    carry_cols=carry_cols,
)

# Save aggregated data
feature_columns = [f"PC_{i}" for i in range(tvn_normalized.shape[1])]
aggregated_embeddings_df = pd.DataFrame(
    aggregated_embeddings, index=aggregated_metadata.index, columns=feature_columns
)
aggregated_cell_data = (
    pd.concat([aggregated_metadata, aggregated_embeddings_df], axis=1)
    .sort_values("cell_count", ascending=False)
    .reset_index(drop=True)
)
aggregated_cell_data.to_csv(snakemake.output[0], sep="\t", index=False)
