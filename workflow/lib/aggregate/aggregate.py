"""Aggregate the aligned cells to one TVN profile per perturbation with mantispy.

Available functions:
- aggregate_perturbations: Filter cells on perturbation score, then take each perturbation's median or mean profile
"""

import anndata as ad
import mantispy as mt
import numpy as np
import pandas as pd

from lib.aggregate.feature_table import _profile_table


def aggregate_perturbations(
    adata: ad.AnnData,
    perturbation_name_col: str,
    method: str = "median",
    ps_probability_threshold: float | None = None,
    ps_percentile_threshold: float | None = None,
) -> pd.DataFrame:
    """Aggregate the aligned cells' TVN components to one row per perturbation.

    Cells whose perturbation_score is below a threshold are dropped (missing scores kept), then
    mt.tl.aggregate takes each Metadata_Label group's median or mean of obsm["X_tvn"].

    Args:
        adata (ad.AnnData): Aligned cells with obsm["X_tvn"], Metadata_Label (the perturbation
            name, controls renamed "<name>_<id>"), perturbation_score and perturbation_auc.
        perturbation_name_col (str): Name of the perturbation column in the output.
        method (str): "median" or "mean", passed to mt.tl.aggregate as func.
        ps_probability_threshold (float | None): Minimum perturbation_score a cell keeps.
        ps_percentile_threshold (float | None): Minimum perturbation_score as a quantile (0-1)
            of the scores left after the probability threshold.

    Returns:
        pd.DataFrame: brieflow 1.5.2's aggregated table: perturbation_name_col, cell_count,
            perturbation_auc, aggregated_perturbation_score when a threshold is set, then
            PC_0 ... PC_n; one row per perturbation, by decreasing cell_count.
    """
    thresholded = (
        ps_probability_threshold is not None or ps_percentile_threshold is not None
    )
    if thresholded:
        score = adata.obs["perturbation_score"].to_numpy()
        keep = np.ones(adata.n_obs, dtype=bool)
        if ps_probability_threshold is not None:
            keep &= np.isnan(score) | (score >= ps_probability_threshold)
        if ps_percentile_threshold is not None:
            cutoff = np.nanpercentile(score[keep], ps_percentile_threshold * 100)
            keep &= np.isnan(score) | (score >= cutoff)
        if not keep.any():
            raise ValueError("No cells left after the perturbation score thresholds")
        adata = adata[keep].copy()
        adata.obsm["perturbation_score"] = score[keep, None]

    by = ["Metadata_Label"]
    profiles = mt.tl.aggregate(adata, by=by, func=method, min_cells=1, use_rep="X_tvn")
    # mantispy sorts groups by the label's categories; 1.5.2's groupby sorted the names
    order = np.argsort(np.asarray(profiles.obs["Metadata_Label"], dtype=object))
    table = _profile_table(profiles, {"Metadata_Label": perturbation_name_col}, order)
    table.columns = [*table.columns[:2], *(f"PC_{i}" for i in range(profiles.n_vars))]
    table.insert(
        2, "perturbation_auc", profiles.obs["perturbation_auc"].to_numpy()[order]
    )
    if thresholded:
        scores = mt.tl.aggregate(
            adata, by=by, func=method, min_cells=1, use_rep="perturbation_score"
        )
        # float64 as 1.5.2 wrote it: its float32 medians and the NaN of unscored groups
        table.insert(
            3,
            "aggregated_perturbation_score",
            np.asarray(scores.X)[order, 0].astype(np.float64),
        )
    return table.sort_values("cell_count", ascending=False).reset_index(drop=True)
