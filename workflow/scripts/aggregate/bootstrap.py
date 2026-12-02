"""Test each gene and construct against the control guides with mantispy."""

import mantispy as mt

from lib.aggregate.bootstrap import bootstrap_tables, select_bootstrap_features

# Settings the mantispy calls cannot express yet
for _param_name in ["group_cols", "bootstrap_reference_group", "pseudogene_patterns"]:
    if snakemake.params.get(_param_name) not in (None, [], {}):
        raise ValueError(f"{_param_name} is not supported on the mantispy branch yet")
if snakemake.params.bootstrap_control_scope != "pooled":
    raise ValueError(
        "bootstrap_control_scope is not supported on the mantispy branch yet"
    )
if snakemake.params.get("num_sims") is not None:
    print("num_sims has no effect: mantispy computes the bootstrap null exactly")

print("Loading single-cell features data...")
cells = mt.io.read(snakemake.input[0])
print(f"Features data shape: {cells.shape}")
if cells.n_obs == 0:
    raise ValueError(f"No cells in {snakemake.input[0]}: nothing to bootstrap")

features = select_bootstrap_features(
    list(cells.var_names),
    snakemake.params.bootstrap_features_fp,
    snakemake.params.bootstrap_extra_features,
)
print(
    f"Using {len(features)} features for bootstrap analysis (from {cells.n_vars} total)"
)

construct_results, gene_results = bootstrap_tables(
    cells,
    features,
    exclusion_string=snakemake.params.exclusion_string,
    control_scope=snakemake.params.bootstrap_control_scope,
)
construct_results.to_csv(snakemake.output[0], sep="\t", index=False)
gene_results.to_csv(snakemake.output[1], sep="\t", index=False)
print(
    f"Bootstrap complete: {len(construct_results)} constructs, {len(gene_results)} genes"
)
