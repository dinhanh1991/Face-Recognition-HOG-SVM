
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
    class_names: list[str]
) -> str:
    """
    Predict the identity of a single face image.

    Args:
        image: Grayscale face image with shape (height, width).
        model: Trained SVM classifier.
        class_names: Names corresponding to model class labels.

    Returns:
        Predicted identity name.

    Raises:
        ValueError: If the input image or class mapping is invalid.
    """
    if len(class_names) != len(model.classes_):
        raise ValueError(
            "Number of class names must match model classes."
        )

    features = extract_hog_features(image)

    predicted_label = model.predict(features)[0]

    class_mapping = dict(
        zip(model.classes_, class_names)
    )

    if predicted_label not in class_mapping:
        raise ValueError("Predicted label is not in class mapping.")

    return class_mapping[predicted_label]
