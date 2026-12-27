
"""
Data preprocessing module.

Responsible for validating face image data and splitting
the dataset into training and testing sets.
"""

import numpy as np
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
TEST_SIZE = 0.2


def validate_dataset(
    images: np.ndarray,
    labels: np.ndarray
) -> None:
    """
    Validate image and label arrays.

    Args:
        images: Face images with shape (n_samples, height, width).
        labels: Corresponding class labels.

    Raises:
        ValueError: If the dataset is invalid.
    """
    images = np.asarray(images)
    labels = np.asarray(labels)

    if images.ndim != 3:
        raise ValueError(
            "Images must have shape (n_samples, height, width)."
        )

    if labels.ndim != 1:
        raise ValueError("Labels must be a 1D array.")

    if len(images) != len(labels):
        raise ValueError(
            "Number of images must match number of labels."
        )

    if len(images) == 0:
        raise ValueError("Dataset must not be empty.")

    if not np.isfinite(images).all():
        raise ValueError("Images contain NaN or infinite values.")

    if not np.isfinite(labels).all():
        raise ValueError("Labels contain NaN or infinite values.")

    if len(np.unique(labels)) < 2:
        raise ValueError("Dataset must contain at least two classes.")


def split_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
) -> tuple:
    """
    Split dataset into stratified training and testing sets.

    Args:
        images: Face image array.
        labels: Corresponding class labels.
        test_size: Proportion of test samples.
        random_state: Random seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test.
    """
    validate_dataset(images, labels)

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    return train_test_split(
        images,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )
