"""
Prediction module.

Provides functions for predicting face identities
using a trained HOG + SVM model.
"""

import numpy as np

from src.feature_extraction import extract_hog_features


def predict_face(
    image: np.ndarray,
    model,
    class_names: list[str],
) -> str:
    """
    Predict the identity of a single grayscale face image.

    class_names must be ordered by the numeric class labels:
    class_names[0] is the name for label 0, and so on.
    """
    if not hasattr(model, "classes_"):
        raise ValueError("Model must be a fitted classifier.")

    # Pipeline exposes classes_ but may not expose n_features_in_
    # when its first step is set to "passthrough".
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model

    if not hasattr(estimator, "n_features_in_"):
        raise ValueError("The model's final estimator must be fitted.")

    if not class_names or not all(
        isinstance(name, str) and name.strip() for name in class_names
    ):
        raise ValueError("class_names must contain non-empty strings.")

    model_classes = np.asarray(model.classes_)
    expected_classes = np.arange(len(class_names))

    if not np.array_equal(model_classes, expected_classes):
        raise ValueError(
            "Model classes must be consecutive integer labels starting at 0."
        )

    features = extract_hog_features(image)
    expected_features = estimator.n_features_in_

    if features.shape[1] != expected_features:
        raise ValueError(
            f"Feature dimension mismatch: expected {expected_features}, "
            f"got {features.shape[1]}."
        )

    predicted_label = int(model.predict(features)[0])
    return class_names[predicted_label]
