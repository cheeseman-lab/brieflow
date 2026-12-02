import mantispy as mt

from lib.aggregate.anndata_io import to_anndata, to_cell_data
from lib.aggregate.cell_data_utils import load_metadata_cols, split_cell_data
from lib.aggregate.filter import filter_by_well

# Validate required params
for _param_name in [
    "metadata_cols_fp",
    "perturbation_name_col",
    "channel_names",
    "control_key",
]:
    if getattr(snakemake.params, _param_name, None) is None:
        raise ValueError(f"Required config parameter '{_param_name}' is not set")

# Load cell data, split as 1.5.2 split each well's file
combo_cells = mt.io.read(snakemake.input[0])
use_classifier = snakemake.params.get("use_classifier", False)
metadata_cols = load_metadata_cols(
    snakemake.params.metadata_cols_fp,
    include_classification_cols=use_classifier,
)
metadata, features = split_cell_data(to_cell_data(combo_cells), metadata_cols)
del combo_cells

# Filter each plate/well on its own cells; stack the wells in combo-table order, as 1.5.2 pooled them
metadata, features, dropped_by_well, empty_wells = filter_by_well(
    metadata,
    features,
    ["plate", "well"],
    wells=snakemake.params.plate_wells,
    filter_queries=snakemake.params.filter_queries,
    perturbation_name_col=snakemake.params.perturbation_name_col,
    drop_cols_threshold=snakemake.params.drop_cols_threshold,
    drop_rows_threshold=snakemake.params.drop_rows_threshold,
    impute=snakemake.params.impute,
    channel_names=snakemake.params.channel_names,
    contamination=snakemake.params.contamination,
)

# Save filtered data
filtered = to_anndata(
    metadata,
    features,
    snakemake.params.perturbation_name_col,
    snakemake.params.perturbation_id_col,
    snakemake.params.control_key,
    snakemake.params.batch_cols,
    sort_wells=False,
)
del metadata, features
filtered.uns["brieflow"]["dropped_by_well"] = dropped_by_well
filtered.uns["brieflow"]["empty_wells"] = empty_wells
print(f"Filtered object: {filtered.n_obs} cells x {filtered.n_vars} features")
mt.io.write(filtered, snakemake.output[0])
