import mantispy as mt
import pandas as pd

from lib.aggregate.cell_data_utils import load_metadata_cols
from lib.aggregate.bootstrap import create_pseudogene_groups
from lib.aggregate.feature_table import build_feature_table

# Validate required params
for _param_name in ["perturbation_name_col", "control_key", "metadata_cols_fp"]:
    if getattr(snakemake.params, _param_name, None) is None:
        raise ValueError(f"Required config parameter '{_param_name}' is not set")

# get snakemake parameters
pert_col = snakemake.params.perturbation_name_col
pert_id_col = snakemake.params.perturbation_id_col or pert_col
control_key = snakemake.params.control_key
batch_cols = list(snakemake.params.batch_cols)

# Settings the mantispy calls cannot express yet
if snakemake.params.get("group_cols"):
    raise ValueError("group_cols is not supported on the mantispy branch yet")
if snakemake.params.get("control_name_col") not in (None, pert_col):
    raise ValueError("control_name_col is not supported on the mantispy branch yet")
if batch_cols != ["plate", "well"]:
    raise ValueError("batch_cols is not supported on the mantispy branch yet")
if snakemake.params.num_align_batches != 1:
    print(
        "num_align_batches has no effect on the feature table: every cell is scaled at once"
    )

if pert_id_col == pert_col:
    print(
        f"WARNING: perturbation_id_col is not set, so '{pert_col}' is being used as "
        "the construct ID. Constructs collapse to gene level, which leaves a single "
        "control construct and a bootstrap null that lacks construct-level variance "
        "(p-values will be under-dispersed). Set perturbation_id_col to your "
        "construct column (e.g. cell_barcode_0 or sgRNA_0)."
    )

# Load the filtered cells
print("Loading filtered cells...")
filtered = mt.io.read(snakemake.input[0])

if filtered.n_obs == 0:
    print("WARNING: No cells in input, writing empty outputs")
    mt.io.write(filtered, snakemake.output[0])
    pd.DataFrame().to_csv(snakemake.output[1], sep="\t", index=False)
    pd.DataFrame().to_csv(snakemake.output[2], sep="\t", index=False)
    exit(0)

# Scale on each well's controls, then take construct medians and gene medians of those
features_cells, construct_table, final_gene_table = build_feature_table(
    filtered,
    snakemake.params.feature_normalization,
    perturbation_name_col=pert_col,
    perturbation_id_col=snakemake.params.perturbation_id_col,
    control_key=control_key,
    metadata_cols=load_metadata_cols(
        snakemake.params.metadata_cols_fp, snakemake.params.use_classifier
    ),
    batch_cols=batch_cols,
    drop_cols_threshold=snakemake.params.get("drop_cols_threshold"),
)
del filtered
mt.io.write(features_cells, snakemake.output[0])
feature_cols = list(features_cells.var_names)
del features_cells
print(f"\nSaved center-scaled cell data to: {snakemake.output[0]}")
print(f"Construct table shape: {construct_table.shape}")
print(f"Gene table shape: {final_gene_table.shape}")
gene_columns = [pert_col, "cell_count"] + feature_cols

# Add pseudo-gene entries if specified
pseudogene_patterns = snakemake.params.pseudogene_patterns

if pseudogene_patterns:
    print("Adding pseudo-gene entries to gene table...")
    pseudogene_groups, _ = create_pseudogene_groups(
        construct_table, pseudogene_patterns, pert_col, seed=42
    )

    pseudogene_rows = []

    for pseudogene_group in pseudogene_groups:
        pseudogene_id = pseudogene_group["pseudogene_id"]
        constructs = pseudogene_group["constructs"]

        print(f"  Creating gene table entry for: {pseudogene_id}")

        # Get construct IDs from this pseudo-gene group
        construct_ids_in_group = [c[pert_id_col] for c in constructs]

        # Find matching rows in construct_table
        group_mask = construct_table[pert_id_col].isin(construct_ids_in_group)
        group_constructs = construct_table[group_mask]

        if len(group_constructs) == 0:
            print(f"    Warning: No matching constructs found for {pseudogene_id}")
            continue

        # Aggregate features (median across constructs)
        feature_medians = group_constructs[feature_cols].median()

        # Sum cell counts
        total_cells = group_constructs["cell_count"].sum()

        # Create pseudo-gene row
        pseudogene_row = {pert_col: pseudogene_id, "cell_count": total_cells}
        pseudogene_row.update(feature_medians.to_dict())

        pseudogene_rows.append(pseudogene_row)

        print(
            f"    Aggregated {len(group_constructs)} constructs, {total_cells} total cells"
        )

    if pseudogene_rows:
        # Create DataFrame from pseudo-gene rows
        pseudogene_df = pd.DataFrame(pseudogene_rows)

        # Ensure column order matches final_gene_table
        pseudogene_df = pseudogene_df[gene_columns]

        # Append to final gene table
        final_gene_table = pd.concat(
            [final_gene_table, pseudogene_df], ignore_index=True
        )

        print(f"Added {len(pseudogene_rows)} pseudo-gene entries to gene table")
        print(f"Final gene table shape: {final_gene_table.shape}")

    # Also modify construct table - change gene names for pseudo-gene constructs
    print("Modifying construct table with pseudo-gene assignments...")

    # Create pseudo-gene construct entries
    pseudogene_construct_rows = []
    original_construct_ids_to_remove = []

    for pseudogene_group in pseudogene_groups:
        pseudogene_id = pseudogene_group["pseudogene_id"]
        for construct in pseudogene_group["constructs"]:
            construct_id = construct[pert_id_col]

            # Find the original construct in construct_table
            construct_mask = construct_table[pert_id_col] == construct_id
            original_construct = construct_table[construct_mask]

            if len(original_construct) > 0:
                # Create new row with pseudo-gene as the "gene"
                new_row = original_construct.iloc[0].copy()
                new_row[pert_col] = pseudogene_id  # Change gene to pseudo-gene name
                pseudogene_construct_rows.append(new_row)
                original_construct_ids_to_remove.append(construct_id)

    if pseudogene_construct_rows:
        # Remove original constructs that are now part of pseudo-genes
        construct_table = construct_table[
            ~construct_table[pert_id_col].isin(original_construct_ids_to_remove)
        ]

        # Add pseudo-gene constructs
        pseudogene_construct_df = pd.DataFrame(pseudogene_construct_rows)
        construct_table = pd.concat(
            [construct_table, pseudogene_construct_df], ignore_index=True
        )

        print(
            f"Modified construct table with {len(pseudogene_construct_rows)} pseudo-gene construct entries"
        )
        print(
            f"Removed {len(original_construct_ids_to_remove)} original construct entries"
        )
        print(f"Final construct table shape: {construct_table.shape}")

# OUTPUT 2 & 3: Save both tables
construct_output = snakemake.output[1]
gene_output = snakemake.output[2]

construct_table.to_csv(construct_output, sep="\t", index=False)
final_gene_table.to_csv(gene_output, sep="\t", index=False)

print(f"\nSaved gene table to: {gene_output}")
print(f"Saved construct table to: {construct_output}")
