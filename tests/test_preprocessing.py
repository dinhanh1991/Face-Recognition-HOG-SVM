import numpy as np
import pytest

from src.preprocessing import validate_dataset, split_dataset


@pytest.fixture
def sample_dataset():
    """Create a small balanced dataset for testing."""
    images = np.random.default_rng(42).random(
        (100, 8, 8), dtype=np.float32
    )
    labels = np.repeat(np.arange(5), 20)

    return images, labels


def test_validate_dataset_accepts_valid_data(sample_dataset):
    images, labels = sample_dataset

    assert validate_dataset(images, labels) is None


def test_validate_dataset_rejects_invalid_image_dimensions():
    images = np.zeros((10, 8), dtype=np.float32)
    labels = np.zeros(10, dtype=int)

    with pytest.raises(ValueError):
        validate_dataset(images, labels)


def test_validate_dataset_rejects_mismatched_lengths():
    images = np.zeros((10, 8, 8), dtype=np.float32)
    labels = np.zeros(9, dtype=int)

    with pytest.raises(ValueError):
        validate_dataset(images, labels)


def test_validate_dataset_rejects_empty_data():
    images = np.empty((0, 8, 8), dtype=np.float32)
    labels = np.empty((0,), dtype=int)

    with pytest.raises(ValueError):
        validate_dataset(images, labels)


def test_validate_dataset_rejects_single_class():
    images = np.zeros((10, 8, 8), dtype=np.float32)
    labels = np.zeros(10, dtype=int)

    with pytest.raises(ValueError):
        validate_dataset(images, labels)


def test_validate_dataset_rejects_non_finite_images():
    images = np.zeros((10, 8, 8), dtype=np.float32)
    labels = np.repeat(np.arange(2), 5)
    images[0, 0, 0] = np.nan

    with pytest.raises(ValueError):
        validate_dataset(images, labels)


def test_split_dataset_preserves_data_shapes(sample_dataset):
    images, labels = sample_dataset

    X_train, X_test, y_train, y_test = split_dataset(images, labels)

    assert X_train.shape[0] == 80
    assert X_test.shape[0] == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_split_dataset_preserves_class_distribution(sample_dataset):
    images, labels = sample_dataset

    _, _, y_train, y_test = split_dataset(images, labels)

    assert len(np.unique(y_train)) == 5
    assert len(np.unique(y_test)) == 5

    for class_label in np.unique(labels):
        assert np.sum(y_test == class_label) == 4


def test_split_dataset_is_reproducible(sample_dataset):
    images, labels = sample_dataset

    first_split = split_dataset(images, labels)
    second_split = split_dataset(images, labels)

    for first, second in zip(first_split, second_split):
        np.testing.assert_array_equal(first, second)


def test_split_dataset_rejects_invalid_test_size(sample_dataset):
    images, labels = sample_dataset

    with pytest.raises(ValueError):
        split_dataset(images, labels, test_size=1.0)
