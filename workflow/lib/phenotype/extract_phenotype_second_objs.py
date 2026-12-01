"""Helper function to extract phenotype features from CellProfiler-like data for secondary objects."""

from itertools import combinations, permutations, product

import numpy as np
import pandas as pd
import skimage.measure
import skimage.morphology
import skimage.filters
import skimage.feature
import skimage.segmentation
from scipy import ndimage as ndi

from lib.external.cp_emulator import (
    grayscale_features_multichannel,
    correlation_features_multichannel,
    shape_features,
    grayscale_columns_multichannel,
    correlation_columns_multichannel,
    shape_columns,
    neighbor_measurements,
)
from lib.shared.feature_extraction import extract_features, extract_features_bare
from lib.shared.file_utils import add_wildcard_columns
from lib.shared.log_filter import log_ndi
from lib.phenotype.constants import DEFAULT_METADATA_COLS

SECOND_OBJ_MAPPING_COLUMNS = [
    "second_obj_id",
    "second_obj_area",
    "second_obj_diameter",
    "distance_to_nucleus",
    "nearest_nucleus_id",
    "cell_id",
    "overlap_ratio",
]


def extract_phenotype_second_objs(
    data_phenotype,
    second_objs,
    wildcards,
    second_obj_cell_mapping_df=None,
    second_obj_channels="all",
    foci_channel=None,
    channel_names=["dapi", "tubulin", "gh2ax", "phalloidin"],
):
    """Extract phenotype features for secondary objects with multi-channel functionality.

    Updated version with proper column ordering matching cp_multichannel.

    Args:
        data_phenotype (numpy.ndarray): Phenotype data array of shape (..., CHANNELS, I, J).
        second_objs (numpy.ndarray): Secondary object segmentation mask with unique integers for each object.
        second_obj_cell_mapping_df (pandas.DataFrame): DataFrame containing the mapping between secondary objects and cells.
        wildcards (dict): Dictionary containing wildcards.
        second_obj_channels (str or list): List of channel indices to consider for secondary object analysis or 'all'.
        foci_channel (int, list, or None, optional): Channel index or list of channel indices for foci detection.
        channel_names (list): List of channel names.

    Returns:
        pandas.DataFrame: DataFrame containing extracted phenotype features for each secondary object.
    """
    # An empty tile measures a placeholder object so its zero-row table keeps every column
    if np.sum(second_objs) == 0:
        print("No secondary objects found for feature extraction.")
        placeholder = np.zeros_like(second_objs)
        placeholder[:8, :8] = 1
        return extract_phenotype_second_objs(
            data_phenotype,
            placeholder,
            wildcards,
            pd.DataFrame(columns=SECOND_OBJ_MAPPING_COLUMNS),
            second_obj_channels,
            foci_channel,
            channel_names,
        )

    # Check if all channels should be used
    if second_obj_channels == "all":
        try:
            second_obj_channels = list(range(data_phenotype.shape[-3]))
        except IndexError:
            second_obj_channels = [0]

    dfs = []

    # Define features
    features = grayscale_features_multichannel.copy()
    features.update(correlation_features_multichannel)
    features.update(shape_features)

    # Define function to create column map
    def make_column_map(channels):
        columns = {}
        # Create columns for grayscale features
        for feat, out in grayscale_columns_multichannel.items():
            columns.update(
                {
                    f"{feat}_{n}": f"{channel_names[ch]}_{renamed}"
                    for n, (renamed, ch) in enumerate(product(out, channels))
                }
            )
        # Create columns for correlation features
        for feat, out in correlation_columns_multichannel.items():
            if feat == "lstsq_slope":
                iterator = permutations
            else:
                iterator = combinations
            columns.update(
                {
                    f"{feat}_{n}": renamed.format(
                        first=channel_names[first], second=channel_names[second]
                    )
                    for n, (renamed, (first, second)) in enumerate(
                        product(out, iterator(channels, 2))
                    )
                }
            )
        # Add shape columns
        columns.update(shape_columns)
        return columns

    # Create column map for secondary objects
    second_obj_columns = make_column_map(second_obj_channels)

    # Extract secondary object features for all channels
    dfs.append(
        extract_features(
            data_phenotype[..., second_obj_channels, :, :],
            second_objs,
            dict(),  # Pass empty dict instead of wildcards here
            features,
            multichannel=True,
        )
        .rename(columns=second_obj_columns)
        .set_index("label")
        .add_prefix("second_obj_")
    )

    # Extract foci features within secondary objects if foci channel is provided
    if foci_channel is not None:
        foci_channels = (
            [foci_channel] if isinstance(foci_channel, int) else foci_channel
        )
        for fc in foci_channels:
            foci = find_foci_in_second_objs(
                data_phenotype[..., fc, :, :],
                second_objs,
                remove_border_foci=True,
            )

            if foci is not None:
                dfs.append(
                    extract_features_bare(foci, second_objs, features=foci_features)
                    .set_index("label")
                    .add_prefix(f"second_obj_{channel_names[fc]}_")
                )

    # Extract secondary object neighbor measurements
    dfs.append(
        neighbor_measurements(second_objs, distances=[1])
        .set_index("label")
        .add_prefix("second_obj_")
    )

    # Concatenate secondary object features
    second_obj_features = pd.concat(dfs, axis=1, join="outer", sort=False).reset_index()

    # Combine with second_obj_cell_mapping_df
    if second_obj_cell_mapping_df is not None:
        second_obj_df = pd.merge(
            second_obj_cell_mapping_df,
            second_obj_features.rename(columns={"label": "second_obj_id"}),
            on="second_obj_id",
            how="left",
            suffixes=("_map", "_feat"),  # left, right
        )

        # If both exist, coalesce into a single second_obj_area column (prefer features).
        if {"second_obj_area_map", "second_obj_area_feat"} <= set(
            second_obj_df.columns
        ):
            second_obj_df["second_obj_area"] = second_obj_df[
                "second_obj_area_feat"
            ].combine_first(second_obj_df["second_obj_area_map"])
            second_obj_df = second_obj_df.drop(
                columns=["second_obj_area_map", "second_obj_area_feat"]
            )
    else:
        second_obj_df = second_obj_features.rename(columns={"label": "second_obj_id"})

    # Add wildcards metadata at the END (they'll be reordered later)
    add_wildcard_columns(second_obj_df, wildcards)

    # Apply column ordering
    second_obj_df = order_dataframe_columns_second_objs(second_obj_df)

    return second_obj_df


def order_dataframe_columns_second_objs(
    df, metadata_cols=None, label_cols=["second_obj_id", "cell_id"]
):
    """Reorder DataFrame columns to put metadata first, then features for secondary objects.

    Args:
        df (pandas.DataFrame): DataFrame to reorder
        metadata_cols (list): List of metadata column names to put first
        label_cols (list): Names of the label columns (second_obj_id, cell_id)

    Returns:
        pandas.DataFrame: DataFrame with reordered columns
    """
    if metadata_cols is None:
        metadata_cols = DEFAULT_METADATA_COLS

    # Start with label columns
    ordered_cols = []
    for col in label_cols:
        if col in df.columns:
            ordered_cols.append(col)

    # Add metadata columns that exist in the DataFrame
    for col in metadata_cols:
        if col in df.columns and col not in ordered_cols:
            ordered_cols.append(col)

    # Categorize remaining feature columns
    remaining_cols = [col for col in df.columns if col not in ordered_cols]

    # Group features by type
    second_obj_features = [
        col for col in remaining_cols if col.startswith("second_obj_")
    ]

    # Add any other columns that don't fit the above patterns
    other_features = [
        col for col in remaining_cols if not col.startswith("second_obj_")
    ]

    # Combine in desired order
    ordered_cols.extend(other_features)  # Any additional metadata/wildcards
    ordered_cols.extend(second_obj_features)

    return df[ordered_cols]


def find_foci_in_second_objs(
    data, second_objs, radius=3, threshold=10, remove_border_foci=False
):
    """Detect foci within secondary objects using a white tophat filter and other processing steps.

    Args:
        data (numpy.ndarray): Input image data.
        second_objs (numpy.ndarray): Secondary object segmentation mask.
        radius (int, optional): Radius of the disk used in the white tophat filter. Default is 3.
        threshold (float, optional): Threshold value for identifying foci in the processed image. Default is 10.
        remove_border_foci (bool, optional): Flag to remove foci touching the secondary object border. Default is False.

    Returns:
        labeled (numpy.ndarray): Labeled segmentation mask of foci within secondary objects.
    """
    # If no secondary objects, return None
    if np.sum(second_objs) == 0:
        return None

    # Create a binary mask for all secondary objects
    second_obj_mask = second_objs > 0

    # Mask the input data to only consider pixels within secondary objects
    masked_data = np.zeros_like(data)
    masked_data[second_obj_mask] = data[second_obj_mask]

    # Apply white tophat filter to highlight foci
    tophat = skimage.morphology.white_tophat(
        masked_data, footprint=skimage.morphology.disk(radius)
    )

    # Apply Laplacian of Gaussian to the filtered image
    tophat_log = log_ndi(tophat, sigma=radius)

    # Threshold the image to create a binary mask
    mask = tophat_log > threshold

    # Remove small objects from the mask
    mask = skimage.morphology.remove_small_objects(mask, min_size=(radius**2))

    # Ensure we only keep foci within secondary objects
    mask = mask & second_obj_mask

    # Label connected components in the mask
    labeled = skimage.measure.label(mask)

    # Apply watershed algorithm to refine segmentation
    labeled = apply_watershed(labeled, smooth=1)

    if remove_border_foci:
        # Create a border mask for secondary objects
        second_obj_border = skimage.segmentation.find_boundaries(second_obj_mask)
        # Remove foci touching the secondary object border
        labeled = remove_border(labeled, second_obj_border)

    return labeled


def apply_watershed(img, smooth=4):
    """Apply the watershed algorithm to the given image to refine segmentation.

    Args:
        img (numpy.ndarray): Input binary image.
        smooth (float, optional): Size of Gaussian kernel used to smooth the distance map. Default is 4.

    Returns:
        result (numpy.ndarray): Labeled image after watershed segmentation.
    """
    # If empty image, return as is
    if np.sum(img) == 0:
        return img

    # Compute the distance transform of the image
    distance = ndi.distance_transform_edt(img)

    if smooth > 0:
        # Apply Gaussian smoothing to the distance transform
        distance = skimage.filters.gaussian(distance, sigma=smooth)

    # Identify local maxima in the distance transform
    local_max_coords = skimage.feature.peak_local_max(
        distance, footprint=np.ones((3, 3)), exclude_border=False
    )

    # Create a boolean mask for peaks
    local_max = np.zeros_like(distance, dtype=bool)
    if len(local_max_coords) > 0:  # Check if any peaks were found
        local_max[tuple(local_max_coords.T)] = (
            True  # Convert coordinates to a boolean mask
        )

        # Label the local maxima
        markers = ndi.label(local_max)[0]

        # Apply watershed algorithm to the distance transform
        result = skimage.segmentation.watershed(-distance, markers, mask=img)
    else:
        # If no peaks found, return the original image
        result = img

    return result.astype(np.uint16)


def remove_border(labels, mask, dilate=2):
    """Remove labeled regions that touch the border of the given mask.

    Args:
        labels (numpy.ndarray): Labeled image.
        mask (numpy.ndarray): Mask indicating the border regions.
        dilate (int, optional): Number of dilation iterations to apply to the mask. Default is 2.

    Returns:
        labels (numpy.ndarray): Labeled image with border regions removed.
    """
    # Dilate the mask to ensure regions touching the border are included
    if dilate > 0:
        mask = skimage.morphology.binary_dilation(mask, np.ones((dilate, dilate)))

    # Identify labels that need to be removed
    remove = np.unique(labels[mask])

    # Remove the identified labels from the labeled image
    labels = labels.copy()
    labels.flat[np.isin(labels, remove).ravel()] = 0

    return labels


# Define foci features specific to secondary objects
foci_features = {
    "foci_count": lambda r: count_labels(r.intensity_image),
    "foci_area": lambda r: (r.intensity_image > 0).sum(),
    "foci_area_ratio": lambda r: (
        (r.intensity_image > 0).sum() / r.area if r.area > 0 else 0
    ),
}


def count_labels(labels, return_list=False):
    """Count the unique non-zero labels in a labeled segmentation mask.

    Args:
        labels (numpy array): Labeled segmentation mask.
        return_list (bool): Flag indicating whether to return the list of unique labels along with the count.

    Returns:
        int or tuple: Number of unique non-zero labels. If return_list is True, returns a tuple containing the count
      and the list of unique labels.
    """
    # Get unique labels in the segmentation mask
    uniques = np.unique(labels)
    # Remove the background label (0)
    ls = np.delete(uniques, np.where(uniques == 0))
    # Count the unique non-zero labels
    num_labels = len(ls)
    # Return the count or both count and list of unique labels based on return_list flag
    if return_list:
        return num_labels, ls
    return num_labels
