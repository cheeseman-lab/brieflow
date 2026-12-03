import mantispy as mt
import pandas as pd

from lib.aggregate.aggregate import aggregate_perturbations

# Validate required params
for _param_name in ["metadata_cols_fp", "perturbation_name_col"]:
    if getattr(snakemake.params, _param_name, None) is None:
        raise ValueError(f"Required config parameter '{_param_name}' is not set")

# Settings the mantispy calls cannot express yet
pert_col = snakemake.params.perturbation_name_col
if snakemake.params.get("group_cols"):
    raise ValueError("group_cols is not supported on the mantispy branch yet")
if snakemake.params.get("control_name_col") not in (None, pert_col):
    raise ValueError("control_name_col is not supported on the mantispy branch yet")

# Load the aligned cells, the TVN components in obsm["X_tvn"]
print("Loading cell data")
aligned = mt.io.read(snakemake.input[0])

# Handle empty input gracefully
if aligned.n_obs == 0:
    print("WARNING: No cells in input, writing empty output")
    pd.DataFrame().to_csv(snakemake.output[0], sep="\t", index=False)
    exit(0)

print(f"Shape of input data: {aligned.shape}")

# Aggregate each perturbation's cells
aggregated_cell_data = aggregate_perturbations(
    aligned,
    pert_col,
    method=snakemake.params.agg_method,
    ps_probability_threshold=snakemake.params.ps_probability_threshold,
    ps_percentile_threshold=snakemake.params.ps_percentile_threshold,
)
aggregated_cell_data.to_csv(snakemake.output[0], sep="\t", index=False)
