
import numpy as np
import pytest

from src.feature_extraction import extract_hog_features


def test_extract_hog_from_single_image():
    image = np.zeros((62, 47), dtype=np.float32)

    features = extract_hog_features(image)

    assert features.shape == (1, 864)
    assert features.dtype == np.float32


def test_extract_hog_from_image_batch():
    images = np.zeros((3, 62, 47), dtype=np.float32)

    features = extract_hog_features(images)

    assert features.shape == (3, 864)
    assert features.dtype == np.float32


def test_extract_hog_rejects_invalid_dimensions():
    images = np.zeros((3, 62), dtype=np.float32)

    with pytest.raises(ValueError):
        extract_hog_features(images)


def test_extract_hog_rejects_empty_batch():
    images = np.empty((0, 62, 47), dtype=np.float32)

    with pytest.raises(ValueError):
        extract_hog_features(images)


def test_extract_hog_rejects_non_finite_values():
    image = np.zeros((62, 47), dtype=np.float32)
    image[0, 0] = np.nan

    with pytest.raises(ValueError):
        extract_hog_features(image)
