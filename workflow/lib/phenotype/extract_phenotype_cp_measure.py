"""Core functionality for CellProfiler feature extraction using cp_measure package."""

import warnings
from tifffile import imread
from itertools import (
    combinations,
    permutations,
)  # used to generate pairs of channels for colocalization

import cp_measure
import numpy as np
import pandas as pd
from cp_measure.bulk import get_multimask_measurements
from cp_measure.featurizer import featurize, make_featurizer_config

# contains core measurements like, intensity, shape, texture etc.
from cp_measure.core import (
    measurecolocalization,
)  # contains colocalization measurements -- more specialized than the bulk ones.
from cp_measure.multimask import (
    measureobjectneighbors,
    measureobjectoverlap,
)  # contains neighbor, overlap measurements -- more specialized than the bulk ones.

# compiled numba backend for every measurement that has one, numpy for the rest
cp_measure.set_accelerator("numba")

# feature families in output column order; shape families ignore the image
CORE_FEATURES = [
    "radial_distribution",
    "radial_zernikes",
    "intensity",
    "sizeshape",
    "zernike",
    "feret",
    "texture",
    "granularity",
]
SHAPE_FEATURES = ["sizeshape", "zernike", "feret"]
CORRELATION_FEATURES = ["costes", "pearson", "manders_fold", "rwc"]


# low level feature extraction - one featurizer call measures one feature family on every channel (pair) of a mask
def get_family_features(data_phenotype, mask, channel_names, family):
    """Measure one cp_measure feature family on all channels of one mask.

    Args:
        data_phenotype (np.ndarray): Multi-channel image data (CHANNELS, HEIGHT, WIDTH)
        mask (np.ndarray): Segmentation mask
        channel_names (list): List of channel names
        family (str): Feature family from CORE_FEATURES or CORRELATION_FEATURES

    Returns:
        dict: Featurizer columns of the form {'feature__channel[__channel2]': measurements}
    """
    flags = {
        name if name in CORE_FEATURES else f"correlation_{name}": name == family
        for name in CORE_FEATURES + CORRELATION_FEATURES
    }
    # ordered mode fits Costes in both channel orders, as the permutation loop always has
    config = make_featurizer_config(
        list(channel_names), objects=["object"], costes_pair_mode="ordered", **flags
    )
    values, columns, _ = featurize(data_phenotype[None], mask[None, None], config)
    features = dict(zip(columns, values.T))

    # Manders and RWC run once per channel pair; the reverse order swaps coefficients _1 and _2
    for ch1_name, ch2_name in combinations(channel_names, 2):
        pair, reverse = f"__{ch1_name}__{ch2_name}", f"__{ch2_name}__{ch1_name}"
        for key in [key for key in features if key.endswith(pair)]:
            feature = key.removesuffix(pair)
            if feature + reverse not in features:
                swapped = feature[:-1] + {"1": "2", "2": "1"}[feature[-1]]
                features[feature + reverse] = features[swapped + pair]
    return features


# low level feature extraction - extracts all neighbor relationship metrics between two masks
def get_neighbor_features(mask1, mask2, prefix=""):
    """Extract neighbor relationship features (Type 3: 2 masks).

    Args:
        mask1 (np.ndarray): First segmentation mask
        mask2 (np.ndarray): Second segmentation mask
        prefix (str): Prefix for feature names

    Returns:
        dict: Dictionary of extracted features of the form {'label':[measurements,],}
    """
    results = {}  # initializing dict of extracted features
    measurements = get_multimask_measurements().items()
    # Extract all neighbor measurements, one failure never dropping the others
    for name, measure_func in measurements:
        try:
            features = measure_func(
                mask1,
                mask2,
            )
        except Exception as e:
            warnings.warn(f"cp_measure {name} failed on {prefix!r}: {e}")
            continue
        # Add prefix to feature names to ID source
        if prefix:
            features = {f"{prefix}_{k}": v for k, v in features.items()}
        results.update(features)
    return results


# INTEGRATION: orchestrates all measurements, matches the existing implementation, catering to Snakemake
# 1 Single-object features for each channel-mask combination, params: mask + 1 img
# 2 Colocalization features between all channel pairs, params: mask + 2 imgs
# 2 Neighbor features between different mask types, params: 2 masks
# NOTE: 1 & 2 both specified to be "type 1" functions on cp measure readme (fns are categorized by their parameters)
def extract_phenotype_cp_measure(
    data_phenotype,
    nuclei,
    cells,
    cytoplasms=None,
    channel_names=None,
):
    """Extract comprehensive phenotype features using cp_measure.

    Args:
        data_phenotype (np.ndarray): Multi-channel image data (CHANNELS, HEIGHT, WIDTH)
        nuclei (np.ndarray): Nuclear segmentation mask
        cells (np.ndarray): Cell segmentation mask
        cytoplasms (np.ndarray, optional): Cytoplasm segmentation mask
        channel_names (list, optional): List of channel names
        wildcards (dict, optional): Snakemake wildcards

    Returns:
        pd.DataFrame: DataFrame containing all extracted features
    """
    # Input validation
    if not isinstance(data_phenotype, np.ndarray) or data_phenotype.ndim != 3:
        raise ValueError("data_phenotype must be 3D array (channels, height, width)")
    for mask, mask_name in [
        (nuclei, "nuclei"),
        (cells, "cells"),
        (cytoplasms, "cytoplasms"),
    ]:
        if mask is not None:
            if not isinstance(mask, np.ndarray) or mask.ndim != 2:
                raise ValueError(f"{mask_name} must be a 2D array (height, width)")

    print("Starting feature extraction...")

    # Print input shapes and types
    print("\nInput data properties:")
    print(f"data_phenotype: shape={data_phenotype.shape}, dtype={data_phenotype.dtype}")
    print(f"nuclei: shape={nuclei.shape}, dtype={nuclei.dtype}")
    if cells is not None:
        print(f"cells: shape={cells.shape}, dtype={cells.dtype}")
    else:
        print("cells: None (cell segmentation disabled)")
    if cytoplasms is not None:
        print(f"cytoplasms: shape={cytoplasms.shape}, dtype={cytoplasms.dtype}")
    else:
        print("cytoplasms: None")

    # Creating default channel names in the case that channel name list not provided
    if channel_names is None:
        channel_names = [f"ch{i}" for i in range(data_phenotype.shape[0])]

    # Process each mask type if it contains objects
    masks = [
        (mask, mask_name)
        for mask, mask_name in [
            (nuclei, "nucleus"),
            (cells, "cell"),
            (cytoplasms, "cytoplasm"),
        ]
        if mask is not None and np.any(mask > 0)
    ]
    correlation_features = CORRELATION_FEATURES if len(channel_names) > 1 else []

    all_features = []

    try:
        # Measure every feature family once per mask, one failure never dropping the others
        print("Measuring feature families...")
        measured = {}
        for mask, mask_name in masks:
            for family in CORE_FEATURES + correlation_features:
                try:
                    measured[mask_name, family] = get_family_features(
                        data_phenotype, mask, channel_names, family
                    )
                except Exception as e:
                    warnings.warn(f"cp_measure {family} failed on {mask_name!r}: {e}")
                    measured[mask_name, family] = {}

        # 1. Single object features (shape families repeated under every channel)
        print("Computing single object features...")
        for channel_name in channel_names:
            for mask, mask_name in masks:
                prefix = f"{mask_name}_{channel_name}_"
                features = {}
                for family in CORE_FEATURES:
                    suffix = "" if family in SHAPE_FEATURES else f"__{channel_name}"
                    features.update(
                        {
                            f"{prefix}_{key.removesuffix(suffix)}": values
                            for key, values in measured[mask_name, family].items()
                            if key.endswith(suffix)
                        }
                    )
                if features:
                    all_features.append(pd.DataFrame(features))

        # 2. Colocalization features
        print("Computing colocalization features...")
        for ch1_name, ch2_name in permutations(channel_names, 2):
            suffix = f"__{ch1_name}__{ch2_name}"
            for mask, mask_name in masks:
                prefix = f"{mask_name}_{ch1_name}_{ch2_name}_coloc_"
                features = {}
                for family in correlation_features:
                    features.update(
                        {
                            f"{prefix}_{key.removesuffix(suffix)}": values
                            for key, values in measured[mask_name, family].items()
                            if key.endswith(suffix)
                        }
                    )
                if features:
                    all_features.append(pd.DataFrame(features))

        # 3. Neighbor features
        print("Computing neighbor features...")
        # Process each mask pair if both contain objects
        mask_pairs = [
            (nuclei, nuclei, "nucleus"),
            (cytoplasms, cytoplasms, "cytoplasm"),
            (cells, cells, "cell"),
        ]

        for mask1, mask2, prefix in mask_pairs:
            if (
                mask1 is not None
                and mask2 is not None
                and np.any(mask1 > 0)
                and np.any(mask2 > 0)
            ):
                features = get_neighbor_features(mask1, mask2, f"{prefix}_neighbor_")
                if features:
                    all_features.append(pd.DataFrame(features))

    except Exception as e:
        print(f"Error during feature extraction: {str(e)}")
        return pd.DataFrame()

    # Combine all features
    print("Combining features...")
    if not all_features:
        print("Warning: No features were extracted")
        return pd.DataFrame()

    features_df = pd.concat(all_features, axis=1)

    return features_df
