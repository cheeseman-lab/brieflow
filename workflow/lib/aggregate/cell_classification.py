"""Cell classification module for the Brieflow workflow.

This module provides functionality to classify cells based on their features,
such as identifying mitotic cells vs interphase cells. It contains a base
classifier class and implementations of specific classifiers.
"""

from abc import ABC, abstractmethod

import dill
from sklearn.preprocessing import RobustScaler
import numpy as np


class CellClassifier(ABC):
    """Base class for cell classifiers."""

    @abstractmethod
    def classify_cells(self, metadata, features):
        """Classify cells based on feature data.

        Takes DataFrames with metadata and features for cells.
        Uses features to determine the class of each cell and the confidence
        of that classification.

        Args:
            metadata (pd.DataFrame): DataFrame containing metadata for cells.
            features (pd.DataFrame): DataFrame containing feature data for cells.

        Returns:
            tuple: (metadata, features) - Modified DataFrames with classification
                  results added to metadata.
        """
        print("No classification method defined! Returning orginal cell data...")

    def save(self, filename):
        """Save the classifier to a file.

        Args:
            filename (str): Path to save the serialized classifier.
        """
        with open(filename, "wb") as f:
            dill.dump(self, f)

    @staticmethod
    def load(filename):
        """Load a classifier from a file.

        Args:
            filename (str): Path to the serialized classifier file. If None, returns None.

        Returns:
            CellClassifier: The loaded classifier instance, or None if filename is None.
        """
        if filename is None:
            return None
        with open(filename, "rb") as f:
            return dill.load(f)


class NaiveMitoticClassifier(CellClassifier):
    """Simple mitotic cell classifier based on threshold values.

    Classifies cells as either 'mitotic' or 'interphase' based on a threshold
    applied to a specified feature after robust scaling.
    """

    def __init__(self, threshold_variable="nucleus_DAPI_median", mitotic_threshold=4.5):
        """Initialize the naive mitotic classifier.

        Args:
            threshold_variable (str): The feature name to use for classification.
                Defaults to "nucleus_DAPI_median".
            mitotic_threshold (float): The threshold value above which cells are
                considered mitotic after robust scaling. Defaults to 4.5.
        """
        self.threshold_variable = threshold_variable
        self.mitotic_threshold = mitotic_threshold

    def classify_cells(self, metadata, features):
        """Classify cells as mitotic or interphase based on threshold.

        Args:
            metadata (pd.DataFrame): DataFrame containing metadata for cells.
            features (pd.DataFrame): DataFrame containing feature data for cells.

        Returns:
            tuple: (metadata, features) - Modified DataFrames with 'class' and
                  'confidence' columns added to metadata.
        """
        # Filter out rows with NA in threshold variable
        valid_mask = features[self.threshold_variable].notna()
        metadata = metadata.loc[valid_mask]
        features = features.loc[valid_mask]

        # Extract just the threshold variable we need
        threshold_values = features[self.threshold_variable].astype(float)

        # Scale only this single feature
        threshold_values_scaled = (
            RobustScaler()
            .fit_transform(threshold_values.values.reshape(-1, 1))
            .flatten()
        )

        # Classify cells
        classes = np.where(
            threshold_values_scaled > self.mitotic_threshold, "mitotic", "interphase"
        )

        # Compute confidence
        confidences = np.zeros(len(features))
        for cl in ["mitotic", "interphase"]:
            idx = np.where(classes == cl)[0]
            if len(idx) > 0:
                sorted_idx = idx[np.argsort(threshold_values.iloc[idx])]
                if cl == "interphase":
                    sorted_idx = sorted_idx[::-1]  # Reverse for interphase
                for rank, i in enumerate(sorted_idx):
                    confidences[i] = (rank + 1) / len(sorted_idx)

        # Insert class and confidence columns
        metadata.loc[:, "class"] = classes
        metadata.loc[:, "confidence"] = confidences

        return metadata, features


def classify_and_threshold(
    metadata, features, classifier, class_title, class_mapping, confidence_thresholds
):
    """Classify cells, add the standard class and confidence columns, and apply thresholds.

    Args:
        metadata (pd.DataFrame): Cell metadata.
        features (pd.DataFrame): Cell features, aligned with metadata.
        classifier (CellClassifier): Loaded classifier.
        class_title (str | None): Column the classifier writes its class IDs to, e.g. "cell_stage".
        class_mapping (dict | None): e.g. {"label_to_class": {1: "Mitotic", 2: "Interphase"}}.
        confidence_thresholds: Scalar or per-class thresholds, see apply_confidence_thresholds.

    Returns:
        tuple: (metadata, features) for the cells kept, with classification columns in metadata.
    """
    metadata, features = classifier.classify_cells(metadata, features)

    # Add standard 'class' and 'confidence' columns using the mapping
    if class_title:
        confidence_col = f"{class_title}_confidence"
        if class_mapping and "label_to_class" in class_mapping:
            label_to_class = class_mapping["label_to_class"]
            # Convert numeric IDs to string labels
            metadata["class"] = metadata[class_title].map(
                lambda x: label_to_class.get(x, label_to_class.get(str(x), str(x)))
            )
        else:
            # No mapping available, use numeric values as strings
            metadata["class"] = metadata[class_title].astype(str)
        # Add standard confidence column
        metadata["confidence"] = metadata[confidence_col]

    # Thresholds are keyed by numeric class ID, so threshold on the original class_title column
    threshold_class_col = class_title if class_title else "class"
    return apply_confidence_thresholds(
        metadata, features, confidence_thresholds, class_col=threshold_class_col
    )


def apply_confidence_thresholds(metadata, features, thresholds, class_col="class"):
    """Apply per-class confidence thresholds with mode support.

    Args:
        metadata: DataFrame with classification results (must have class_col and 'confidence')
        features: DataFrame with feature data (aligned with metadata)
        thresholds: Either a scalar threshold (legacy) or dict of per-class thresholds:
            {class_id: {"threshold": float, "mode": "exclude"|"reassign"}, ...}
        class_col: Name of the column containing class predictions

    Returns:
        Filtered (metadata, features) tuple
    """
    if thresholds is None:
        return metadata, features

    before_count = len(metadata)

    # Handle legacy scalar threshold format
    if isinstance(thresholds, (int, float)):
        mask = metadata["confidence"] >= thresholds
        metadata = metadata[mask]
        features = features[mask]
        print(
            f"Filtered by confidence >= {thresholds}: {before_count} -> {len(metadata)} cells"
        )
        return metadata, features

    # Handle new per-class threshold format
    if not isinstance(thresholds, dict):
        print(
            f"Warning: Unrecognized threshold format {type(thresholds)}, skipping filtering"
        )
        return metadata, features

    # Build mask for cells to keep
    keep_mask = np.ones(len(metadata), dtype=bool)

    for class_id, config in thresholds.items():
        # Handle both int and string keys (YAML may parse as either)
        class_id = int(class_id) if isinstance(class_id, str) else class_id

        if isinstance(config, (int, float)):
            # Simple threshold value
            threshold = config
            mode = "exclude"
        elif isinstance(config, dict):
            threshold = config.get("threshold", 0.5)
            mode = config.get("mode", "exclude")
        else:
            print(f"Warning: Unrecognized config format for class {class_id}, skipping")
            continue

        # Find cells of this class
        class_mask = metadata[class_col] == class_id
        class_confidence = metadata.loc[class_mask, "confidence"]

        # Apply threshold based on mode
        if mode == "exclude":
            # Drop cells below threshold
            low_conf_mask = class_mask & (metadata["confidence"] < threshold)
            keep_mask = keep_mask & ~low_conf_mask
            dropped = low_conf_mask.sum()
            print(
                f"Class {class_id}: excluded {dropped} cells below threshold {threshold}"
            )

        elif mode == "reassign":
            # For reassign mode, we'd need to re-predict with the classifier
            # For now, treat as exclude (reassign requires classifier access)
            low_conf_mask = class_mask & (metadata["confidence"] < threshold)
            keep_mask = keep_mask & ~low_conf_mask
            dropped = low_conf_mask.sum()
            print(
                f"Class {class_id}: excluded {dropped} cells below threshold {threshold} (reassign mode not yet implemented in pipeline)"
            )

        else:
            print(f"Warning: Unknown mode '{mode}' for class {class_id}, using exclude")
            low_conf_mask = class_mask & (metadata["confidence"] < threshold)
            keep_mask = keep_mask & ~low_conf_mask

    metadata = metadata[keep_mask]
    features = features[keep_mask]
    print(f"Total after thresholding: {before_count} -> {len(metadata)} cells")

    return metadata, features
