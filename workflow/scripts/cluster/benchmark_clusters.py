import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    }
)

from lib.cluster.phate_leiden_clustering import (
    filter_by_perturbation_auc,
    phate_leiden_pipeline,
)
from lib.cluster.benchmark_clusters import (
    run_benchmark_analysis,
    save_json_results,
)
from lib.cluster.scrape_benchmarks import (
    filter_complexes,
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

aggregated_data = pd.read_csv(snakemake.input[0], sep="\t")
phate_leiden_clustering = pd.read_csv(snakemake.input[1], sep="\t")

aggregated_data = filter_by_perturbation_auc(
    aggregated_data,
    snakemake.params.perturbation_name_col,
    snakemake.params.control_key,
    snakemake.params.perturbation_auc_threshold,
    control_scope=snakemake.params.get("control_scope", "pooled"),
    reference_group=snakemake.params.get("control_reference_group", None),
)

# create baseline data by shuffling columns independently
shuffled_aggregated_data = aggregated_data.copy()
feature_start_idx = shuffled_aggregated_data.columns.get_loc("PC_0")
feature_cols = shuffled_aggregated_data.columns[feature_start_idx:]
for col in feature_cols:
    shuffled_aggregated_data[col] = np.random.permutation(
        shuffled_aggregated_data[col].values
    )

phate_leiden_clustering_shuffled = phate_leiden_pipeline(
    shuffled_aggregated_data,
    int(snakemake.params.leiden_resolution),
    snakemake.params.phate_distance_metric,
)

cluster_datasets = {
    "Real": phate_leiden_clustering,
    "Shuffled": phate_leiden_clustering_shuffled,
}

string_pair_benchmark = pd.read_csv(snakemake.params.string_pair_benchmark_fp, sep="\t")
pair_recall_benchmarks = {
    "STRING": string_pair_benchmark,
}

corum_group_benchmark = pd.read_csv(snakemake.params.corum_group_benchmark_fp, sep="\t")
kegg_group_benchmark = pd.read_csv(snakemake.params.kegg_group_benchmark_fp, sep="\t")
group_enrichment_benchmarks = {
    "CORUM": filter_complexes(
        corum_group_benchmark,
        phate_leiden_clustering,
        snakemake.params.perturbation_name_col,
        snakemake.params.control_key,
    ),
    "KEGG": filter_complexes(
        kegg_group_benchmark,
        phate_leiden_clustering,
        snakemake.params.perturbation_name_col,
        snakemake.params.control_key,
    ),
}

(
    integrated_results,
    combined_tables,
    global_metrics,
    enrichment_pie_charts,
    enrichment_bar_charts,
) = run_benchmark_analysis(
    cluster_datasets,
    string_pair_benchmark,
    corum_group_benchmark,
    kegg_group_benchmark,
    snakemake.params.perturbation_name_col,
    snakemake.params.control_key,
)

# Save the results
save_json_results(integrated_results["Real"], snakemake.output[0])
save_json_results(integrated_results["Shuffled"], snakemake.output[1])
combined_tables["Real"].to_csv(snakemake.output[2], sep="\t", index=False)
combined_tables["Shuffled"].to_csv(snakemake.output[3], sep="\t", index=False)
save_json_results(global_metrics["Real"], snakemake.output[4])
save_json_results(global_metrics["Shuffled"], snakemake.output[5])
save_figure(
    enrichment_pie_charts["Real"],
    snakemake.output[6],
    transparent=snakemake.params.transparent_figures,
)
save_figure(
    enrichment_pie_charts["Shuffled"],
    snakemake.output[7],
    transparent=snakemake.params.transparent_figures,
)
save_figure(
    enrichment_bar_charts["Real"],
    snakemake.output[8],
    transparent=snakemake.params.transparent_figures,
)
save_figure(
    enrichment_bar_charts["Shuffled"],
    snakemake.output[9],
    transparent=snakemake.params.transparent_figures,
)
