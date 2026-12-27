import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.prediction import predict_face


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "svm_hog_optimized.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


@pytest.fixture(scope="module")
def packaged_model():
    """Load the packaged model and its class-name metadata."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        pytest.skip("Packaged model or metadata file is not available.")

    model = joblib.load(MODEL_PATH)

    with METADATA_PATH.open(encoding="utf-8-sig") as file:
        metadata = json.load(file)

    class_names = metadata["dataset_config"]["class_names"]

    return model, class_names


def test_predict_face_returns_known_class_name(packaged_model):
    model, class_names = packaged_model
    image = np.zeros((62, 47), dtype=np.float32)

    prediction = predict_face(image, model, class_names)

    assert prediction in class_names


def test_predict_face_rejects_wrong_number_of_class_names(packaged_model):
    model, class_names = packaged_model
    image = np.zeros((62, 47), dtype=np.float32)

    with pytest.raises(ValueError):
        predict_face(image, model, class_names[:-1])


def test_predict_face_rejects_feature_dimension_mismatch(packaged_model):
    model, class_names = packaged_model
    image = np.zeros((64, 47), dtype=np.float32)

    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        predict_face(image, model, class_names)


def test_predict_face_rejects_unfitted_model():
    from sklearn.svm import SVC

    image = np.zeros((62, 47), dtype=np.float32)
    model = SVC()

    with pytest.raises(ValueError, match="fitted classifier"):
        predict_face(image, model, ["Class A", "Class B"])
