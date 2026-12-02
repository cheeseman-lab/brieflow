import warnings

import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    }
)

from lib.cluster.cluster_eval import plot_cluster_sizes
from lib.cluster.phate_leiden_clustering import (
    filter_by_perturbation_auc,
    phate_leiden_pipeline,
    plot_phate_leiden_clusters,
    calculate_potential_to_nontargeting,
)
from lib.shared.eval import save_figure

# mantispy's Leiden passes scanpy the key_added argument scanpy 1.13 deprecates
warnings.filterwarnings(
    "ignore", message="The argument key_added is deprecated", category=FutureWarning
)

# Validate required params
for _param_name in ["perturbation_name_col", "control_key"]:
    if getattr(snakemake.params, _param_name, None) is None:
        raise ValueError(f"Required config parameter '{_param_name}' is not set")

# load aggregated data
aggregated_data = pd.read_csv(snakemake.input[0], sep="\t")

aggregated_data = filter_by_perturbation_auc(
    aggregated_data,
    snakemake.params.perturbation_name_col,
    snakemake.params.control_key,
    snakemake.params.perturbation_auc_threshold,
    control_scope=snakemake.params.get("control_scope", "pooled"),
    reference_group=snakemake.params.get("control_reference_group", None),
)

# cluster aggregated data
phate_leiden_clustering, potential_df = phate_leiden_pipeline(
    aggregated_data,
    int(snakemake.params.leiden_resolution),
    snakemake.params.phate_distance_metric,
    return_potential=True,
)

# add uniprot information
uniprot_data = pd.read_csv(snakemake.params.uniprot_data_fp, sep="\t")
# Expand the rows of the uniprot data to deal with synonyms and homologs
uniprot_data = uniprot_data.dropna(subset=["gene_names"])
expanded_df = (
    uniprot_data.assign(gene_name=uniprot_data["gene_names"].str.split())
    .explode("gene_name")
    .rename(
        columns={
            "entry": "uniprot_entry",
            "function": "uniprot_function",
            "link": "uniprot_link",
        }
    )
)
expanded_df["position"] = expanded_df.groupby(level=0).cumcount()
expanded_df = expanded_df[
    ["gene_name", "position", "uniprot_entry", "uniprot_function", "uniprot_link"]
]
uniprot_data = expanded_df.sort_values(["gene_name", "position"]).drop_duplicates(
    "gene_name", keep="first"
)
uniprot_data = uniprot_data[
    ["gene_name", "uniprot_entry", "uniprot_function", "uniprot_link"]
]
# merge uniprot data with clustering results
phate_leiden_clustering = phate_leiden_clustering.merge(
    uniprot_data, how="left", left_on="gene_symbol_0", right_on="gene_name"
).drop(columns="gene_name")

# calculate potential to nontargeting
average_distance_df = calculate_potential_to_nontargeting(
    potential_df,
    snakemake.params.control_key,
    control_scope=snakemake.params.get("control_scope", "pooled"),
    reference_group=snakemake.params.get("control_reference_group", None),
    group_cols=snakemake.params.get("group_cols", None),
)

# merge clustering data with potential_df
phate_leiden_clustering = phate_leiden_clustering.merge(
    average_distance_df, how="left", left_on="gene_symbol_0", right_on="gene_symbol_0"
)

# save clustering results
phate_leiden_clustering.to_csv(snakemake.output[0], sep="\t", index=False)

# plot cluster sizes
cluster_size_fig = plot_cluster_sizes(phate_leiden_clustering)
save_figure(
    cluster_size_fig,
    snakemake.output[1],
    transparent=snakemake.params.transparent_figures,
)

# plot clusters
clusters_fig = plot_phate_leiden_clusters(
    phate_leiden_clustering,
    snakemake.params.perturbation_name_col,
    snakemake.params.control_key,
)
save_figure(
    clusters_fig, snakemake.output[2], transparent=snakemake.params.transparent_figures
)
