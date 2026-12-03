"""Bootstrap tests of each gene and construct against the control guides, through mantispy.

Available functions:
- select_bootstrap_features: Pick the features the bootstrap tests
- bootstrap_tables: Test genes and constructs with mantispy, laid out as 1.5.2's tables
- create_pseudogene_groups: Group constructs into pseudo-genes based on patterns
"""

import random
from typing import Any, Dict, List, Optional, Tuple, Union

import anndata as ad
import mantispy as mt
import numpy as np
import pandas as pd

from lib.aggregate.cell_data_utils import get_feature_table_cols

NEG_LOG10_CAP = -np.log10(np.finfo(np.float64).eps)
BOOTSTRAP_METHODS = ("stouffer", "order", "fisher", "median")
BOOTSTRAP_MEDIANS = ("lower", "midpoint")


def select_bootstrap_features(
    feature_cols: List[str],
    bootstrap_features_fp: Optional[str] = None,
    extra_tags: Optional[List[str]] = None,
) -> List[str]:
    """Pick the features the bootstrap tests.

    Args:
        feature_cols (List[str]): Features of the feature table, in its order.
        bootstrap_features_fp (str, optional): File of feature names, one per line; when
            set, only these are tested, in the file's order. Defaults to None.
        extra_tags (List[str], optional): Substring tags added to the default
            nucleus/cell subset of get_feature_table_cols. Defaults to None.

    Returns:
        List[str]: Features to test.
    """
    if bootstrap_features_fp is None:
        return get_feature_table_cols(feature_cols, extra_tags=extra_tags)

    with open(bootstrap_features_fp, "r") as f:
        requested = [line.strip() for line in f if line.strip()]
    available = set(feature_cols)
    selected = [feature for feature in requested if feature in available]
    missing = set(requested) - set(selected)
    if missing:
        print(
            f"Warning: {len(missing)} requested features not found in data: {missing}"
        )
    return selected


def bootstrap_tables(
    adata: ad.AnnData,
    features: List[str],
    exclusion_string: Optional[str] = None,
    control_scope: str = "pooled",
    method: str = "stouffer",
    median: str = "lower",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Test each gene and construct against the control guides with mt.tl.bootstrap_features.

    A construct's null draws one control construct in proportion to its cells, resamples as
    many of its cells as the construct has and takes their median; `method` combines a gene's
    constructs into one test, and method="median", median="midpoint" is 1.5.2's test of the
    median of its constructs' medians. mantispy computes these nulls exactly, so there are no
    simulations. Each control construct is its
    own gene, tested against the control constructs other than itself (test_reference); with
    fewer than two control constructs they are not tested and keep empty p-values.

    Args:
        adata (ad.AnnData): Cells written by generate_feature_table (Metadata_Label,
            Metadata_Control_Type and, when perturbation_id_col is set, Metadata_sgRNA).
        features (List[str]): Features to test, in output column order.
        exclusion_string (str, optional): Constructs whose Metadata_Label contains it are
            not tested and get no row; control cells stay in the null. Defaults to None.
        control_scope (str, optional): mantispy control_scope. Defaults to "pooled".
        method (str, optional): mantispy's gene test, one of BOOTSTRAP_METHODS. Defaults
            to "stouffer".
        median (str, optional): The median of an even count, one of BOOTSTRAP_MEDIANS.
            Defaults to "lower".

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (construct_results, gene_results).
            construct_results: "gene", "construct", "sample_size", then
            "<feature>_pval", "_neg_log10_pval", "_fdr", "_neg_log10_fdr" per feature,
            one row per construct sorted by gene and construct.
            gene_results: "gene", "num_constructs", "total_cells", then the same
            per-feature columns, one row per gene sorted by gene.
            Controls are named by Metadata_Label ("<gene>_<id>"), and "_fdr" holds
            mantispy's Benjamini-Hochberg q-values over the tested rows.

    Raises:
        ValueError: If method or median is not one mantispy accepts.
    """
    if method not in BOOTSTRAP_METHODS:
        raise ValueError(
            f"aggregate.bootstrap_method must be one of {', '.join(BOOTSTRAP_METHODS)}, "
            f"got {method!r}"
        )
    if median not in BOOTSTRAP_MEDIANS:
        raise ValueError(
            f"aggregate.bootstrap_median must be one of {', '.join(BOOTSTRAP_MEDIANS)}, "
            f"got {median!r}"
        )
    replicate = "Metadata_sgRNA" if "Metadata_sgRNA" in adata.obs else "Metadata_Label"
    is_control = (adata.obs["Metadata_Control_Type"].astype(str) == "negcon").to_numpy()
    reported = np.ones(adata.n_obs, dtype=bool)
    if exclusion_string is not None:
        labels = adata.obs["Metadata_Label"].astype(str)
        reported = ~labels.str.contains(exclusion_string, na=False).to_numpy()
    rows = is_control | reported
    cells = adata[rows, features].copy()
    # Metadata_Label names each control construct apart, so each is its own group
    test_reference = cells.obs.loc[is_control[rows], replicate].nunique() >= 2
    if not test_reference:
        print(
            "WARNING: fewer than two control constructs; control constructs are not tested"
        )
    mt.tl.bootstrap_features(
        cells,
        groupby="Metadata_Label",
        replicate=replicate,
        reference="negcon",
        control_scope=control_scope,
        method=method,
        median=median,
        test_reference=test_reference,
    )

    obs = pd.DataFrame(
        {
            "gene": cells.obs["Metadata_Label"].astype(str).to_numpy(),
            "construct": cells.obs[replicate].astype(str).to_numpy(),
            "tested": ~is_control[rows] | test_reference,
        }
    )[reported[rows]]
    constructs = (
        obs.groupby(["gene", "construct"], sort=True)
        .agg(
            tested=("tested", "first"),
            sample_size=("tested", "size"),
        )
        .reset_index()
    )
    genes = (
        obs.groupby("gene", sort=True)
        .agg(
            tested=("tested", "first"),
            num_constructs=("construct", "nunique"),
            total_cells=("construct", "size"),
        )
        .reset_index()
    )

    results = cells.uns["mantispy"]
    construct_results = _with_pvalues(
        constructs,
        ["gene", "construct", "sample_size"],
        results["bootstrap_guides"].rename(
            columns={"group": "gene", "replicate": "construct"}
        ),
        ["gene", "construct"],
        features,
    )
    gene_results = _with_pvalues(
        genes,
        ["gene", "num_constructs", "total_cells"],
        results["bootstrap"].rename(columns={"group": "gene"}),
        ["gene"],
        features,
    )
    return construct_results, gene_results


def create_pseudogene_groups(
    construct_features_df: pd.DataFrame,
    pseudogene_patterns: Dict[str, Dict[str, Union[str, int]]],
    perturbation_col: str,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Group constructs into pseudo-genes based on patterns.

    Args:
        construct_features_df (pd.DataFrame): DataFrame containing construct features.
        pseudogene_patterns (Dict[str, Dict[str, Union[str, int]]]): Dictionary mapping
            category names to pattern configurations. Each configuration should contain
            'pattern' (str) and 'constructs_per_pseudogene' (int) keys.
        perturbation_col (str): Name of the column containing perturbation identifiers.
        seed (int, optional): Random seed for reproducible grouping. Defaults to 42.

    Returns:
        Tuple[List[Dict[str, Any]], pd.DataFrame]: A tuple containing:
            - List of pseudo-gene group dictionaries with 'pseudogene_id', 'category',
              and 'constructs' keys
            - DataFrame of remaining individual constructs not grouped into pseudo-genes
    """
    if not pseudogene_patterns:
        return [], construct_features_df

    print(f"Pseudogene patterns provided: {pseudogene_patterns}")
    print(f"Using random seed: {seed}")

    # Set random seed for reproducible grouping
    random.seed(seed)

    pseudogene_groups = []
    remaining_constructs = construct_features_df.copy()

    for category_name, config in pseudogene_patterns.items():
        pattern = config["pattern"]
        constructs_per_pseudogene = config["constructs_per_pseudogene"]

        print(f"Processing category '{category_name}' with pattern '{pattern}'")

        # Find constructs matching this pattern
        mask = remaining_constructs[perturbation_col].str.match(pattern, na=False)
        matching_constructs = remaining_constructs[mask]

        if len(matching_constructs) == 0:
            print(
                f"  No constructs found matching pattern '{pattern}' for category '{category_name}'"
            )
            continue

        print(
            f"  Found {len(matching_constructs)} constructs matching pattern '{pattern}'"
        )
        print(f"  Examples: {matching_constructs[perturbation_col].head(3).tolist()}")

        # Remove matched constructs from remaining pool
        remaining_constructs = remaining_constructs[~mask]

        # Sort constructs by ID for deterministic ordering before shuffle
        construct_list = matching_constructs.sort_values(perturbation_col).to_dict(
            "records"
        )

        # Shuffle with seeded random state
        random.shuffle(construct_list)

        # Create pseudo-gene groups
        pseudogene_counter = 1
        for i in range(0, len(construct_list), constructs_per_pseudogene):
            group = construct_list[i : i + constructs_per_pseudogene]
            pseudogene_id = f"{category_name}_pseudogene_{pseudogene_counter:02d}"

            pseudogene_groups.append(
                {
                    "pseudogene_id": pseudogene_id,
                    "category": category_name,
                    "constructs": group,
                }
            )
            pseudogene_counter += 1

        print(
            f"  Created {pseudogene_counter - 1} pseudo-genes for category '{category_name}'"
        )

    print(f"Total pseudo-genes created: {len(pseudogene_groups)}")
    print(f"Remaining individual constructs: {len(remaining_constructs)}")

    return pseudogene_groups, remaining_constructs


def _with_pvalues(
    rows: pd.DataFrame,
    columns: List[str],
    results: pd.DataFrame,
    key_cols: List[str],
    features: List[str],
) -> pd.DataFrame:
    """Lay mantispy's tidy results out as one row per entry of `rows`, four columns per feature.

    Args:
        rows (pd.DataFrame): Output rows, with `columns`, `key_cols` and a boolean "tested".
        columns (List[str]): Leading output columns, taken from `rows`.
        results (pd.DataFrame): mantispy's results: `key_cols`, "feature", "pvalue",
            "qvalue".
        key_cols (List[str]): Columns identifying a tested row in both frames.
        features (List[str]): Features, in output column order.

    Returns:
        pd.DataFrame: `columns`, then "<feature>_pval", "_neg_log10_pval", "_fdr",
            "_neg_log10_fdr" per feature; untested rows hold NaN, and the -log10 columns
            are capped at -log10 of float64's machine epsilon (15.65), which a p- or
            q-value of 0 gets.
    """
    tested = rows["tested"].to_numpy()
    keys = pd.MultiIndex.from_frame(rows.loc[tested, key_cols])
    wide = results.set_index([*key_cols, "feature"])[["pvalue", "qvalue"]].unstack(
        "feature"
    )
    # A single key unstacks to a flat index; make it a MultiIndex like `keys`
    wide.index = pd.MultiIndex.from_frame(wide.index.to_frame()[key_cols])
    wide = wide.loc[keys]

    values = {}
    for name in ("pvalue", "qvalue"):
        values[name] = np.full((len(rows), len(features)), np.nan)
        values[name][tested] = wide[name][features].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore"):
        neg_log10 = {
            name: np.minimum(-np.log10(array), NEG_LOG10_CAP)
            for name, array in values.items()
        }

    out = {column: rows[column].to_numpy() for column in columns}
    for j, feature in enumerate(features):
        out[f"{feature}_pval"] = values["pvalue"][:, j]
        out[f"{feature}_neg_log10_pval"] = neg_log10["pvalue"][:, j]
        out[f"{feature}_fdr"] = values["qvalue"][:, j]
        out[f"{feature}_neg_log10_fdr"] = neg_log10["qvalue"][:, j]
    return pd.DataFrame(out)
