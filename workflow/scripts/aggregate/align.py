import warnings

import mantispy as mt

from lib.aggregate.align import align_cells, feature_table_cells
from lib.aggregate.cell_data_utils import load_metadata_cols

# 1.5.2 drew the perturbation score's folds over cells, which mantispy warns about
warnings.filterwarnings(
    "ignore", message="replicate=None draws folds over cells", category=UserWarning
)

# Validate required params
for _param_name in ["metadata_cols_fp", "perturbation_name_col", "control_key"]:
    if getattr(snakemake.params, _param_name, None) is None:
        raise ValueError(f"Required config parameter '{_param_name}' is not set")

# Settings the mantispy calls cannot express yet
pert_col = snakemake.params.perturbation_name_col
batch_cols = list(snakemake.params.batch_cols)
if snakemake.params.get("control_name_col") not in (None, pert_col):
    raise ValueError("control_name_col is not supported on the mantispy branch yet")
if batch_cols != ["plate", "well"]:
    raise ValueError("batch_cols is not supported on the mantispy branch yet")

# Load the filtered cells' metadata
filtered = mt.io.read(snakemake.input.filtered, backed="r")

if filtered.n_obs == 0:
    print("WARNING: No cells in input, writing empty output")
    mt.io.write(filtered.to_memory(), snakemake.output[0])
    exit(0)

# The cells the feature table scaled on each well's controls and imputed
print(f"Number of rows across all wells: {filtered.n_obs}")
scaled = feature_table_cells(filtered, mt.io.read(snakemake.input.features))
del filtered

aligned = align_cells(
    scaled,
    perturbation_name_col=pert_col,
    perturbation_id_col=snakemake.params.perturbation_id_col,
    control_key=snakemake.params.control_key,
    metadata_cols=load_metadata_cols(
        snakemake.params.metadata_cols_fp, snakemake.params.use_classifier
    ),
    batch_cols=batch_cols,
    variance_or_ncomp=snakemake.params.variance_or_ncomp,
    tvn_batch_correction=snakemake.params.tvn_batch_correction,
    skip_perturbation_score=snakemake.params.skip_perturbation_score,
    ps_n_folds=snakemake.params.ps_n_folds,
    ps_min_cells=snakemake.params.ps_min_cells,
)
del scaled

# Save the aligned cells, the TVN components in X and obsm["X_tvn"]
mt.io.write(aligned, snakemake.output[0])
