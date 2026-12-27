
"""
HOG feature extraction module.

Responsible for extracting Histogram of Oriented Gradients (HOG)
features from grayscale face images.
"""

import numpy as np
from skimage.feature import hog


HOG_CONFIG = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def extract_hog_features(images: np.ndarray) -> np.ndarray:
    """
    Extract HOG features from one image or a batch of images.

    Args:
        images: A grayscale image with shape (height, width),
                or a batch with shape (n_samples, height, width).

    Returns:
        A float32 feature matrix with shape (n_samples, n_features).

    Raises:
        ValueError: If the input has an invalid shape or contains
                    non-finite values.
    """
    images = np.asarray(images, dtype=np.float32)

    if images.ndim == 2:
        images = images[np.newaxis, ...]

    if images.ndim != 3:
        raise ValueError(
            "Expected a 2D grayscale image or a 3D batch of images."
        )

    if images.shape[0] == 0:
        raise ValueError("Input image batch must not be empty.")

    if not np.isfinite(images).all():
        raise ValueError("Images contain NaN or infinite values.")

    feature_vectors = [
        hog(
            image,
            **HOG_CONFIG,
            feature_vector=True
        )
        for image in images
    ]

    return np.asarray(feature_vectors, dtype=np.float32)
