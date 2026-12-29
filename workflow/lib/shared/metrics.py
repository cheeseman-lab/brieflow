"""Generate metrics for a brieflow run."""

import pandas as pd
from pathlib import Path
import numpy as np
import json
import sys
import io
import pyarrow.parquet as pq
import warnings

from lib.shared.compartment_utils import (
    add_compartment_metadata,
    add_compartment_path,
    get_default_compartment_combo,
    normalize_compartment_combo_table,
)
from lib.shared.file_utils import get_filename

warnings.filterwarnings("ignore", category=UserWarning)


def get_preprocess_stats(config, sbs_tiff_dirs=None, phenotype_tiff_dirs=None):
    """Get preprocessing statistics including tile counts.

    Args:
        config: Configuration dictionary
        sbs_tiff_dirs: Optional list of directories to count SBS TIFF files from.
            If None, uses the default root_fp/preprocess/images/sbs.
        phenotype_tiff_dirs: Optional list of directories to count phenotype TIFF files from.
            If None, uses the default root_fp/preprocess/images/phenotype.

    Returns:
        dict: Statistics including sbs_tiles, phenotype_tiles, nd2_files
    """
    # Get paths from config
    sbs_samples_fp = Path(config["preprocess"]["sbs_samples_fp"])
    phenotype_samples_fp = Path(config["preprocess"]["phenotype_samples_fp"])

    # Load the sample TSV files with pandas
    sbs_samples = pd.read_csv(sbs_samples_fp, sep="\t")
    phenotype_samples = pd.read_csv(phenotype_samples_fp, sep="\t")

    # Count rows in each TSV file
    sbs_input_count = len(sbs_samples)
    phenotype_input_count = len(phenotype_samples)

    # Build list of SBS and phenotype image directories
    root_fp = Path(config["all"]["root_fp"])
    if sbs_tiff_dirs is None:
        sbs_zarr_dir = root_fp / "preprocess" / "sbs"
        sbs_tiff_dirs = [root_fp / "preprocess" / "images" / "sbs"]
    else:
        sbs_zarr_dir = None
        sbs_tiff_dirs = [Path(d) for d in sbs_tiff_dirs]

    if phenotype_tiff_dirs is None:
        phenotype_zarr_dir = root_fp / "preprocess" / "phenotype"
        phenotype_tiff_dirs = [root_fp / "preprocess" / "images" / "phenotype"]
    else:
        phenotype_zarr_dir = None
        phenotype_tiff_dirs = [Path(d) for d in phenotype_tiff_dirs]

    # Count tiles from OME-Zarr stores when present, otherwise fall back to TIFFs
    sbs_tile_count = _count_zarr_tiles(sbs_zarr_dir)
    if sbs_tile_count == 0:
        for d in sbs_tiff_dirs:
            if d.exists():
                sbs_tile_count += len(list(d.glob("**/*.tiff")))

    phenotype_tile_count = _count_zarr_tiles(phenotype_zarr_dir)
    if phenotype_tile_count == 0:
        for d in phenotype_tiff_dirs:
            if d.exists():
                phenotype_tile_count += len(list(d.glob("**/*.tiff")))

    return {
        "sbs_tiles": sbs_tile_count,
        "phenotype_tiles": phenotype_tile_count,
        "nd2_files": sbs_input_count + phenotype_input_count,
    }


def get_sbs_stats(config):
    """Get SBS (Sequencing by Synthesis) statistics.

    Args:
        config: Configuration dictionary

    Returns:
        dict: Statistics including total cells, barcode percentages, and mapping info
    """
    # Extract paths from config
    root_fp = Path(config["all"]["root_fp"])
    sbs_eval_dir = root_fp / "sbs" / "eval"

    # Load mapping overview data (supports both nested plate and flat layouts)
    mapping_overview_files = sorted(
        set(sbs_eval_dir.glob("mapping/*/mapping_overview.tsv"))
        | set(sbs_eval_dir.glob("**/mapping/*__mapping_overview.tsv"))
    )

    # Initialize metrics
    total_cells = 0
    one_gene_cells_percent = 0
    one_or_more_barcodes_percent = 0
    total_with_barcode = 0
    total_with_unique_gene = 0

    if mapping_overview_files:
        # Combine all mapping overview files
        map_dfs = []
        for file in mapping_overview_files:
            df = pd.read_csv(file, sep="\t")
            map_dfs.append(df)

        if map_dfs:
            map_combined = pd.concat(map_dfs)

            # Get total cells from mapping overview
            total_cells = map_combined["total_cells__count"].sum()

            # Calculate averages across all wells
            one_or_more_barcodes_percent = map_combined[
                "1_or_more_barcodes__percent"
            ].mean()
            one_gene_cells_percent = map_combined["1_gene_cells__percent"].mean()

            # Sum the counts
            total_with_barcode = map_combined["1_or_more_barcodes__count"].sum()
            total_with_unique_gene = map_combined["1_gene_cells__count"].sum()

    return {
        "total_cells": total_cells,
        "percent_cells_with_barcode": one_or_more_barcodes_percent,
        "percent_cells_with_unique_mapping": one_gene_cells_percent,
        "total_with_barcode": total_with_barcode,
        "total_with_unique_gene": total_with_unique_gene,
    }


def get_phenotype_stats(config):
    """Get phenotype statistics including cell counts and feature counts.

    Args:
        config: Configuration dictionary

    Returns:
        dict: Statistics including total cells and feature count
    """
    from lib.phenotype.constants import DEFAULT_METADATA_COLS

    # Extract paths from config
    root_fp = Path(config["all"]["root_fp"])
    phenotype_eval_dir = root_fp / "phenotype" / "eval" / "segmentation"
    phenotype_parquet_dir = root_fp / "phenotype" / "parquets"

    # Initialize the total cells counter
    total_cells = 0

    # Find all segmentation overview files (nested plate and flat layouts)
    seg_overview_files = sorted(
        set(phenotype_eval_dir.glob("*/segmentation_overview.tsv"))
        | set(phenotype_eval_dir.glob("*__segmentation_overview.tsv"))
    )

    if seg_overview_files:
        # Combine all segmentation overview files
        seg_dfs = []
        for file in seg_overview_files:
            df = pd.read_csv(file, sep="\t")
            seg_dfs.append(df)

        if seg_dfs:
            seg_combined = pd.concat(seg_dfs)
            # Sum the final_cells column to get total cells (fallback to final_nuclei if needed)
            if "final_cells" in seg_combined.columns:
                total_cells = seg_combined["final_cells"].sum()
            elif "final_nuclei" in seg_combined.columns:
                total_cells = seg_combined["final_nuclei"].sum()
            else:
                total_cells = 0

    # Read schema from the first non-empty parquet file without walking the full tree
    feature_count = 0
    parquet_candidates = phenotype_parquet_dir.glob("*/*/*/*/phenotype_cp.parquet")
    parquet_schema = _first_populated_parquet_schema(parquet_candidates)
    if parquet_schema is None:
        parquet_schema = _first_populated_parquet_schema(
            phenotype_parquet_dir.glob("**/*__phenotype_cp.parquet")
        )

    if parquet_schema is not None:
        all_columns = parquet_schema.names

        # Calculate feature count by subtracting metadata columns
        metadata_cols_found = [
            col for col in DEFAULT_METADATA_COLS if col in all_columns
        ]
        feature_count = len(all_columns) - len(metadata_cols_found)

    return {"total_cells": total_cells, "feature_count": feature_count}


def get_merge_stats(config):
    """Get merge statistics from merge summary files.

    Args:
        config: Configuration dictionary

    Returns:
        dict: Statistics including total cells, matched cells, and mapping rates
    """
    root_fp = Path(config["all"]["root_fp"])
    merge_eval_dir = root_fp / "merge" / "eval"

    # Find merge summary files (new format: P-{plate}__merge_summary.tsv)
    summary_files = list(merge_eval_dir.glob("*__merge_summary.tsv"))

    if not summary_files:
        return {"error": "No merge summary files found"}

    # Aggregate across all plates
    total_ph_cells = 0
    total_sbs_cells = 0
    total_match_pairs = 0
    total_unique_ph = 0
    total_unique_sbs = 0
    total_with_barcode = 0
    total_single_gene = 0
    plate_summaries = []

    for file in summary_files:
        df = pd.read_csv(file, sep="\t")

        # Get TOTAL row if present, otherwise aggregate wells
        if "TOTAL" in df["well"].values:
            totals = df[df["well"] == "TOTAL"].iloc[0]
        else:
            # Sum countable metrics
            totals = pd.Series(
                {
                    "ph_cells": df["ph_cells"].sum(),
                    "sbs_cells": df["sbs_cells"].sum(),
                    "matched_raw": df["matched_raw"].sum(),
                    "total_match_pairs": df["total_match_pairs"].sum(),
                    "unique_ph_in_merge": df["unique_ph_in_merge"].sum(),
                    "unique_sbs_in_merge": df["unique_sbs_in_merge"].sum(),
                    "cells_with_barcode": df["cells_with_barcode"].sum(),
                    "single_gene_count": df["single_gene_count"].sum(),
                    # Average rate/stat metrics
                    "ph_recovery_rate": df["ph_recovery_rate"].mean(),
                    "sbs_recovery_rate": df["sbs_recovery_rate"].mean(),
                    "dist_mean": df["dist_mean"].mean(),
                    "dist_median": df["dist_median"].mean(),
                    "single_gene_rate": df["single_gene_rate"].mean(),
                }
            )

        total_ph_cells += int(totals["ph_cells"])
        total_sbs_cells += int(totals["sbs_cells"])
        total_match_pairs += int(totals["total_match_pairs"])
        total_unique_ph += int(totals["unique_ph_in_merge"])
        total_unique_sbs += int(totals["unique_sbs_in_merge"])
        total_with_barcode += int(totals["cells_with_barcode"])
        total_single_gene += int(totals["single_gene_count"])

        plate_summaries.append(
            {
                "plate": file.stem.split("__")[0],
                "ph_recovery_rate": float(totals["ph_recovery_rate"]),
                "sbs_recovery_rate": float(totals["sbs_recovery_rate"]),
            }
        )

    # Calculate overall rates
    avg_ph_recovery_rate = (
        np.mean([p["ph_recovery_rate"] for p in plate_summaries])
        if plate_summaries
        else 0
    )
    avg_sbs_recovery_rate = (
        np.mean([p["sbs_recovery_rate"] for p in plate_summaries])
        if plate_summaries
        else 0
    )
    single_gene_rate = (
        total_single_gene / total_with_barcode if total_with_barcode > 0 else 0
    )

    return {
        "phenotype_cells": total_ph_cells,
        "sbs_cells": total_sbs_cells,
        "unique_ph_in_merge": total_unique_ph,
        "unique_sbs_in_merge": total_unique_sbs,
        "total_match_pairs": total_match_pairs,
        "cells_with_barcode": total_with_barcode,
        "cells_with_single_gene": total_single_gene,
        "phenotype_recovery_rate": avg_ph_recovery_rate,
        "sbs_recovery_rate": avg_sbs_recovery_rate,
        "single_gene_rate": single_gene_rate,
    }


def get_aggregate_stats(config, n_rows=10000, include_batch_effects=False):
    """Get aggregation statistics including perturbation counts.

    Args:
        config: Configuration dictionary
        n_rows: Optional number of rows to sample for memory efficiency
        include_batch_effects: Whether to calculate batch effect metrics (slow)

    Returns:
        dict: Dictionary with statistics for each cell_class/channel_combo/compartment_combo combination
    """
    root_fp = Path(config["all"]["root_fp"])
    aggregate_dir = root_fp / "aggregate"

    # Load the aggregate combo TSV file from config
    aggregate_combo_fp = Path(config["aggregate"]["aggregate_combo_fp"])
    split_by_compartment = config["aggregate"].get("split_by_compartment", False)
    default_compartment_combo = get_default_compartment_combo(
        config.get("phenotype", {})
    )
    aggregate_combos = normalize_compartment_combo_table(
        pd.read_csv(aggregate_combo_fp, sep="\t"),
        split_by_compartment,
        default_compartment_combo,
    )

    # Get unique cell_class, channel_combo, and compartment_combo combinations
    unique_combos = aggregate_combos[
        ["cell_class", "channel_combo", "compartment_combo"]
    ].drop_duplicates()

    # Get perturbation column name from config
    perturbation_col = config["aggregate"].get("perturbation_name_col", "gene_symbol_0")
    control_key = config["aggregate"].get("control_key", "nontargeting")

    all_results = {}

    for _, combo in unique_combos.iterrows():
        cell_class = combo["cell_class"]
        channel_combo = combo["channel_combo"]
        compartment_combo = combo["compartment_combo"]

        try:
            result = _get_single_aggregate_stats(
                config,
                cell_class,
                channel_combo,
                compartment_combo,
                n_rows,
                root_fp,
                aggregate_dir,
                perturbation_col,
                control_key,
                include_batch_effects,
                split_by_compartment,
            )
            result_key = f"{cell_class}_{channel_combo}"
            if split_by_compartment:
                result_key = f"{result_key}_{compartment_combo}"
            all_results[result_key] = result
        except Exception as e:
            result_key = f"{cell_class}_{channel_combo}"
            result_label = f"{cell_class}/{channel_combo}"
            if split_by_compartment:
                result_key = f"{result_key}_{compartment_combo}"
                result_label = f"{result_label}/{compartment_combo}"
            print(f"Error processing {result_label}: {str(e)}")
            all_results[result_key] = {"error": str(e)}

    return all_results


def _get_single_aggregate_stats(
    config,
    cell_class,
    channel_combo,
    compartment_combo,
    n_rows,
    root_fp,
    aggregate_dir,
    perturbation_col,
    control_key,
    include_batch_effects,
    split_by_compartment,
):
    """Helper function to get stats for a single cell_class/channel_combo/compartment_combo combination."""
    # Load the aggregated TSV file
    data_location = add_compartment_metadata(
        {"cell_class": cell_class, "channel_combo": channel_combo},
        compartment_combo,
        split_by_compartment,
    )
    aggregated_path = (
        aggregate_dir / "tsvs" / get_filename(data_location, "aggregated", "tsv")
    )
    aggregated = pd.read_csv(aggregated_path, sep="\t")

    # Calculate distinct perturbation count and median perturbation cells
    distinct_perturbation_count = len(aggregated[perturbation_col].unique())
    median_perturbation_cells = int(aggregated["cell_count"].median())

    # Count total cells in the final aggregate TSV
    total_aggregated_cells = int(aggregated["cell_count"].sum())

    # Count features in the final aggregate TSV (columns starting with PC_)
    feature_cols = [col for col in aggregated.columns if col.startswith("PC_")]
    feature_count = len(feature_cols)

    # Count total cells from merge_data parquets (pre-filter)
    # Use direct path instead of recursive glob for speed
    merge_data_dir = aggregate_dir / "parquets"
    well_data_location = {
        "plate": "*",
        "well": "*",
        **data_location,
    }
    merge_data_paths = list(
        merge_data_dir.glob(get_filename(well_data_location, "merge_data", "parquet"))
    )

    total_pre_filtered_cells = 0
    for path in merge_data_paths:
        parquet_file = pq.ParquetFile(path)
        total_pre_filtered_cells += parquet_file.metadata.num_rows

    # Count filtered cells from parquet metadata (fast)
    filtered_dir = aggregate_dir / "parquets"
    filtered_paths = list(
        filtered_dir.glob(get_filename(well_data_location, "filtered", "parquet"))
    )

    total_filtered_cells = 0
    for path in filtered_paths:
        parquet_file = pq.ParquetFile(path)
        total_filtered_cells += parquet_file.metadata.num_rows

    result = {
        "cell_class": cell_class,
        "distinct_perturbation_count": distinct_perturbation_count,
        "median_perturbation_cells": median_perturbation_cells,
        "total_pre_filtered_cells": total_pre_filtered_cells,
        "total_filtered_cells": total_filtered_cells,
        "total_aggregated_cells": total_aggregated_cells,
        "feature_count": feature_count,
    }

    # Optional batch effect calculation (slow)
    if include_batch_effects:
        batch_stats = _calculate_batch_effects(
            config,
            cell_class,
            channel_combo,
            compartment_combo,
            n_rows,
            aggregate_dir,
            perturbation_col,
            control_key,
            split_by_compartment,
        )
        result.update(batch_stats)

    return result


def _calculate_batch_effects(
    config,
    cell_class,
    channel_combo,
    compartment_combo,
    n_rows,
    aggregate_dir,
    perturbation_col,
    control_key,
    split_by_compartment,
):
    """Calculate batch effect metrics (pre/post alignment)."""
    from lib.aggregate.cell_data_utils import control_mask
    from lib.phenotype.constants import DEFAULT_METADATA_COLS
    from lib.shared.file_utils import load_parquet_subset
    from sklearn.feature_selection import f_classif

    filtered_dir = aggregate_dir / "parquets"
    # Use direct path instead of recursive glob for speed
    data_location = add_compartment_metadata(
        {
            "plate": "*",
            "well": "*",
            "cell_class": cell_class,
            "channel_combo": channel_combo,
        },
        compartment_combo,
        split_by_compartment,
    )
    filtered_paths = list(
        filtered_dir.glob(get_filename(data_location, "filtered", "parquet"))
    )

    # Load filtered data - sample from a subset of files to avoid
    # opening many files for a tiny number of rows each
    sample_rows = n_rows if n_rows else 5000
    max_files = 10
    rows_per_file = max(100, sample_rows // max_files)

    if len(filtered_paths) == 1:
        filtered = load_parquet_subset(filtered_paths[0], sample_rows)
    elif len(filtered_paths) <= max_files:
        per_file = max(100, sample_rows // len(filtered_paths))
        filtered_dfs = [load_parquet_subset(path, per_file) for path in filtered_paths]
        filtered = pd.concat(filtered_dfs, ignore_index=True)
    else:
        # Sample a subset of files instead of reading tiny amounts from all
        sampled_paths = np.random.choice(filtered_paths, size=max_files, replace=False)
        filtered_dfs = [
            load_parquet_subset(path, rows_per_file) for path in sampled_paths
        ]
        filtered = pd.concat(filtered_dfs, ignore_index=True)

    # Pre-alignment batch effects
    filtered = filtered.dropna(axis=1)
    control_data = filtered[
        control_mask(filtered[perturbation_col], control_key, match="startswith")
    ]

    # Skip if no control data
    if len(control_data) == 0:
        return {
            "pre_alignment_batch_p_median": np.nan,
            "post_alignment_batch_p_median": np.nan,
        }

    metadata_cols = DEFAULT_METADATA_COLS + ["class", "confidence"]
    control_data = control_data.copy()
    control_data["batch"] = (
        control_data["plate"].astype(str) + "_" + control_data["well"]
    )
    cols_to_drop = [c for c in metadata_cols if c in control_data.columns]
    control_data = control_data.drop(columns=cols_to_drop, errors="ignore")

    feature_data = control_data.drop(columns=["batch"])
    non_constant = feature_data.columns[feature_data.var() > 0]
    feature_data = feature_data[non_constant]

    # Sample features if too many (f_classif is O(n_features))
    if len(feature_data.columns) > 1000:
        sampled_features = np.random.choice(
            feature_data.columns, size=1000, replace=False
        )
        feature_data = feature_data[sampled_features]

    X = feature_data.values
    y = control_data["batch"].values
    _, p_vals = f_classif(X, y)
    valid_p_vals = p_vals[~np.isnan(p_vals)]
    pre_align_p_median = np.median(valid_p_vals) if len(valid_p_vals) > 0 else np.nan

    # Post-alignment batch effects
    aligned_location = add_compartment_metadata(
        {"cell_class": cell_class, "channel_combo": channel_combo},
        compartment_combo,
        split_by_compartment,
    )
    aligned_path = (
        aggregate_dir
        / "parquets"
        / get_filename(aligned_location, "aligned", "parquet")
    )

    # Use same sample size as pre-alignment for consistency
    aligned = load_parquet_subset(aligned_path, sample_rows)

    control_aligned = aligned[
        control_mask(aligned[perturbation_col], control_key, match="startswith")
    ].copy()

    # Skip if no control data
    if len(control_aligned) == 0:
        return {
            "pre_alignment_batch_p_median": pre_align_p_median,
            "post_alignment_batch_p_median": np.nan,
        }

    pc_cols = [col for col in control_aligned.columns if col.startswith("PC_")]
    control_aligned["batch"] = (
        control_aligned["plate"].astype(str) + "_" + control_aligned["well"]
    )
    control_aligned = control_aligned[pc_cols + ["batch"]]

    # Sample PCs if too many (for speed)
    if len(pc_cols) > 1000:
        sampled_pcs = np.random.choice(pc_cols, size=1000, replace=False)
        control_aligned = control_aligned[list(sampled_pcs) + ["batch"]]

    X = control_aligned.drop(columns=["batch"]).values
    y = control_aligned["batch"].values
    _, p_vals = f_classif(X, y)
    valid_p_vals = p_vals[~np.isnan(p_vals)]
    post_align_p_median = np.median(valid_p_vals) if len(valid_p_vals) > 0 else np.nan

    return {
        "pre_alignment_batch_p_median": pre_align_p_median,
        "post_alignment_batch_p_median": post_align_p_median,
    }


def get_cluster_stats(config):
    """Get clustering metrics including enrichment analysis results.

    Args:
        config: Configuration dictionary

    Returns:
        dict: Contains detailed_results and summary DataFrames
    """
    root_fp = Path(config["all"]["root_fp"])
    cluster_dir = root_fp / "cluster"

    # Read the cluster_combos.tsv file from config
    cluster_combo_fp = Path(config["cluster"]["cluster_combo_fp"])
    split_by_compartment = config.get("aggregate", {}).get(
        "split_by_compartment", False
    )
    default_compartment_combo = get_default_compartment_combo(
        config.get("phenotype", {})
    )
    cluster_combos = normalize_compartment_combo_table(
        pd.read_csv(cluster_combo_fp, sep="\t"),
        split_by_compartment,
        default_compartment_combo,
    )

    results = []

    for _, row in cluster_combos.iterrows():
        cell_class = row["cell_class"]
        channel_combo = row["channel_combo"]
        compartment_combo = row["compartment_combo"]
        leiden_resolution = row["leiden_resolution"]

        cluster_specific_dir = add_compartment_path(
            cluster_dir / channel_combo,
            compartment_combo,
            split_by_compartment,
        )
        cluster_specific_dir = (
            cluster_specific_dir / cell_class / str(leiden_resolution)
        )

        # Path to metrics files
        combined_table_path = cluster_specific_dir / "CB-Real__combined_table.tsv"
        real_metrics_path = cluster_specific_dir / "CB-Real__global_metrics.json"
        shuffled_metrics_path = (
            cluster_specific_dir / "CB-Shuffled__global_metrics.json"
        )

        if not real_metrics_path.exists():
            continue

        # Count unique clusters
        unique_clusters = 0
        if combined_table_path.exists():
            try:
                combined_table = pd.read_csv(combined_table_path, sep="\t")
                unique_clusters = len(combined_table["cluster"].unique())
            except Exception:
                pass

        # Read real metrics
        try:
            with open(real_metrics_path, "r") as f:
                real_metrics = json.load(f)

            result = {
                "cell_class": cell_class,
                "channel_combo": channel_combo,
                "leiden_resolution": leiden_resolution,
                "unique_clusters": unique_clusters,
                # CORUM metrics
                "corum_enriched": real_metrics.get("CORUM", {}).get(
                    "num_enriched_clusters", 0
                ),
                "corum_proportion": real_metrics.get("CORUM", {}).get(
                    "proportion_enriched", 0
                ),
                # KEGG metrics
                "kegg_enriched": real_metrics.get("KEGG", {}).get(
                    "num_enriched_clusters", 0
                ),
                "kegg_proportion": real_metrics.get("KEGG", {}).get(
                    "proportion_enriched", 0
                ),
                # STRING metrics
                "string_precision": real_metrics.get("STRING", {}).get("precision", 0),
                "string_recall": real_metrics.get("STRING", {}).get("recall", 0),
                "string_f1": real_metrics.get("STRING", {}).get("f1_score", 0),
                "string_true_positives": real_metrics.get("STRING", {}).get(
                    "true_positives", 0
                ),
            }
            if split_by_compartment:
                result["compartment_combo"] = compartment_combo

            # Read shuffled metrics if available
            if shuffled_metrics_path.exists():
                with open(shuffled_metrics_path, "r") as f:
                    shuffled_metrics = json.load(f)
                result["shuffled_corum_proportion"] = shuffled_metrics.get(
                    "CORUM", {}
                ).get("proportion_enriched", 0)
                result["shuffled_kegg_proportion"] = shuffled_metrics.get(
                    "KEGG", {}
                ).get("proportion_enriched", 0)
                result["shuffled_string_f1"] = shuffled_metrics.get("STRING", {}).get(
                    "f1_score", 0
                )

            results.append(result)

        except Exception as e:
            result_label = f"{cell_class}/{channel_combo}"
            if split_by_compartment:
                result_label = f"{result_label}/{compartment_combo}"
            print(f"Error reading metrics for {result_label}/{leiden_resolution}: {e}")

    results_df = pd.DataFrame(results)

    if results_df.empty:
        return {
            "detailed_results": results_df,
            "summary": pd.DataFrame(),
        }

    # Create summary grouped by cell_class
    summary = (
        results_df.groupby("cell_class")
        .agg(
            {
                "unique_clusters": "sum",
                "corum_enriched": "sum",
                "corum_proportion": "mean",
                "kegg_enriched": "sum",
                "kegg_proportion": "mean",
                "string_f1": "mean",
                "string_precision": "mean",
                "string_recall": "mean",
            }
        )
        .reset_index()
    )

    return {
        "detailed_results": results_df,
        "summary": summary,
    }


def get_all_stats(
    config,
    include_batch_effects=False,
    sbs_tiff_dirs=None,
    phenotype_tiff_dirs=None,
    output_fp=None,
):
    """Convenience function to get all pipeline statistics at once with formatted output.

    Args:
        config: Loaded configuration file
        include_batch_effects: Whether to calculate batch effect metrics (slow)
        sbs_tiff_dirs: Optional list of directories to count SBS TIFF files from.
        phenotype_tiff_dirs: Optional list of directories to count phenotype TIFF files from.
        output_fp: Optional file path to save the printed report to.

    Returns:
        dict: Dictionary containing all statistics from different pipeline stages
    """
    # Capture stdout if saving to file
    if output_fp:
        _buffer = io.StringIO()
        _original_stdout = sys.stdout
        sys.stdout = _buffer

    print("=" * 80)
    print("PIPELINE STATISTICS REPORT")
    print("=" * 80)

    stats = {}

    # Preprocessing Statistics
    print("\n[1/6] Gathering preprocessing statistics...")
    stats["preprocess"] = get_preprocess_stats(
        config, sbs_tiff_dirs=sbs_tiff_dirs, phenotype_tiff_dirs=phenotype_tiff_dirs
    )
    print("\n PREPROCESSING STATISTICS:")
    print(f"   - ND2 input files: {stats['preprocess']['nd2_files']:,}")
    print(f"   - SBS tiles generated: {stats['preprocess']['sbs_tiles']:,}")
    print(f"   - Phenotype tiles generated: {stats['preprocess']['phenotype_tiles']:,}")

    # SBS Statistics
    print("\n[2/6] Gathering SBS statistics...")
    stats["sbs"] = get_sbs_stats(config)
    print("\n SBS STATISTICS:")
    print(f"   - Total cells segmented: {stats['sbs']['total_cells']:,}")
    print(
        f"   - Cells with barcode: {stats['sbs']['percent_cells_with_barcode']:.1f}% ({stats['sbs']['total_with_barcode']:,} cells)"
    )
    print(
        f"   - Cells with unique gene mapping: {stats['sbs']['percent_cells_with_unique_mapping']:.1f}% ({stats['sbs']['total_with_unique_gene']:,} cells)"
    )

    # Phenotype Statistics
    print("\n[3/6] Gathering phenotype statistics...")
    stats["phenotype"] = get_phenotype_stats(config)
    print("\n PHENOTYPE STATISTICS:")
    print(f"   - Total cells segmented: {stats['phenotype']['total_cells']:,}")
    print(
        f"   - Number of morphological features: {stats['phenotype']['feature_count']:,}"
    )

    # Merge Statistics
    print("\n[4/6] Gathering merge statistics...")
    stats["merge"] = get_merge_stats(config)
    print("\n MERGE STATISTICS:")
    if "error" not in stats["merge"]:
        merge = stats["merge"]
        ph_cells = merge.get("phenotype_cells", 0)
        sbs_cells = merge.get("sbs_cells", 0)
        match_pairs = merge.get("total_match_pairs", 0)
        with_barcode = merge.get("cells_with_barcode", 0)
        single_gene = merge.get("cells_with_single_gene", 0)
        print(f"   - Phenotype cells segmented: {ph_cells:,}")
        print(f"   - SBS cells segmented: {sbs_cells:,}")
        print(f"   - Total matched cell pairs: {match_pairs:,}")
        print(
            f"   - Phenotype recovery: {merge.get('phenotype_recovery_rate', 0):.1%} ({merge.get('unique_ph_in_merge', 0):,} unique phenotype cells in merge)"
        )
        print(
            f"   - SBS recovery: {merge.get('sbs_recovery_rate', 0):.1%} ({merge.get('unique_sbs_in_merge', 0):,} unique SBS cells in merge)"
        )
        if with_barcode > 0:
            barcode_rate = with_barcode / match_pairs if match_pairs > 0 else 0
            print(
                f"   - Cells with barcode: {with_barcode:,} ({barcode_rate:.1%} of matched pairs)"
            )
        if single_gene > 0:
            print(
                f"   - Cells with single gene: {single_gene:,} ({merge.get('single_gene_rate', 0):.1%} of cells with barcode)"
            )
    else:
        print(f"   [!] {stats['merge']['error']}")

    # Aggregate Statistics
    print("\n[5/6] Gathering aggregation statistics...")
    stats["aggregate"] = get_aggregate_stats(
        config, include_batch_effects=include_batch_effects
    )
    print("\n AGGREGATION STATISTICS:")

    for combo_key, combo_stats in stats["aggregate"].items():
        cell_class = combo_stats.get("cell_class", combo_key.split("_")[0])
        print(f"\n   {combo_key}:")

        if "error" not in combo_stats:
            print(
                f"      - Distinct perturbations: {combo_stats['distinct_perturbation_count']:,}"
            )
            print(
                f"      - Median cells per perturbation: {combo_stats['median_perturbation_cells']:,}"
            )
            print(
                f"      - Total cells (pre-filter): {combo_stats['total_pre_filtered_cells']:,}"
            )
            print(
                f"      - Total cells (post-filter): {combo_stats['total_filtered_cells']:,}"
            )
            print(
                f"      - Total cells (aggregated): {combo_stats['total_aggregated_cells']:,}"
            )
            print(f"      - PC features: {combo_stats['feature_count']}")
            if include_batch_effects and "pre_alignment_batch_p_median" in combo_stats:
                print(
                    f"      - Batch effect (pre/post alignment): {combo_stats['pre_alignment_batch_p_median']:.4f} -> {combo_stats['post_alignment_batch_p_median']:.4f}"
                )
        else:
            print(f"      [!] Error: {combo_stats['error']}")

    # Cluster Statistics
    print("\n[6/6] Gathering clustering statistics...")
    stats["cluster"] = get_cluster_stats(config)
    print("\n CLUSTERING STATISTICS:")

    if not stats["cluster"]["detailed_results"].empty:
        for _, row in stats["cluster"]["detailed_results"].iterrows():
            combo_label = f"{row['cell_class']} - {row['channel_combo']}"
            if "compartment_combo" in row:
                combo_label = f"{combo_label} - {row['compartment_combo']}"
            print(f"\n   {combo_label} (resolution={row['leiden_resolution']}):")
            print(f"      - Clusters: {row['unique_clusters']}")
            print(
                f"      - CORUM enriched: {row['corum_enriched']} ({row['corum_proportion']:.1%})"
            )
            print(
                f"      - KEGG enriched: {row['kegg_enriched']} ({row['kegg_proportion']:.1%})"
            )
            print(
                f"      - STRING F1: {row['string_f1']:.3f} (P={row['string_precision']:.3f}, R={row['string_recall']:.3f})"
            )
    else:
        print("   [!] No clustering results found")

    print("\n" + "=" * 80)
    print("REPORT COMPLETE")
    print("=" * 80)

    # Save report to file if requested
    if output_fp:
        report_text = _buffer.getvalue()
        sys.stdout = _original_stdout
        # Print to console as well
        print(report_text)
        Path(output_fp).parent.mkdir(parents=True, exist_ok=True)
        with open(output_fp, "w") as f:
            f.write(report_text)
        print(f"Report saved to {output_fp}")

    return stats


def _count_zarr_tiles(modality_dir):
    """Count OME-Zarr image tiles across plate stores under a preprocess directory."""
    if modality_dir is None or not modality_dir.exists():
        return 0
    count = 0
    for plate_zarr in sorted(modality_dir.glob("image_*.zarr")):
        for well_meta in plate_zarr.glob("*/*/zarr.json"):
            try:
                meta = json.loads(well_meta.read_text(encoding="utf-8"))
                count += len(
                    meta.get("attributes", {})
                    .get("ome", {})
                    .get("well", {})
                    .get("images", [])
                )
            except (OSError, json.JSONDecodeError):
                continue
    return count


def _first_populated_parquet_schema(paths):
    """Return the schema of the first phenotype parquet that contains cell features."""
    fallback = None
    for path in paths:
        schema = pq.read_schema(path)
        if "label" in schema.names:
            return schema
        if fallback is None:
            fallback = schema
    return fallback
