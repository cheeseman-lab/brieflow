import mantispy as mt

from lib.aggregate.anndata_io import combo_subset
from lib.aggregate.cell_data_utils import COMPARTMENT_PREFIXES

# Validate required params
if snakemake.params.all_channels is None:
    raise ValueError("Required config parameter 'all_channels' is not set")

# Universe of compartment prefixes that may exist in the input; each named secondary object is its own compartment
all_compartments_run = sorted(
    set(COMPARTMENT_PREFIXES) | set(snakemake.params.second_obj_names)
)

# X stays on disk; only the combo's rows and features are loaded
cells = mt.io.read(snakemake.input[0], backed="r")
combo_cells = combo_subset(
    cells,
    snakemake.wildcards.cell_class,
    snakemake.params.plate_wells,
    snakemake.wildcards.channel_combo,
    snakemake.params.compartment_combo,
    snakemake.params.split_col,
    snakemake.params.all_channels,
    all_compartments_run,
)
print(f"Combo object: {combo_cells.n_obs} cells x {combo_cells.n_vars} features")
mt.io.write(combo_cells, snakemake.output[0])
