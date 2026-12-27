# Face Recognition with HOG + SVM

A closed-set face identity classification project using **Histogram of Oriented Gradients (HOG)** for feature extraction and **Support Vector Machine (SVM)** for classification. The project uses the Labeled Faces in the Wild (LFW) dataset provided by scikit-learn.

> **Current evaluation status:** the optimized model achieves 93.02% test accuracy and 91.12% Macro F1, but Macro Recall is 88.26%. Therefore, the current model does **not yet satisfy** a requirement that Precision, Recall, and F1-score must all be at least 90%.

## 1. Project objectives

- Explore and preprocess a real face-image dataset.
- Extract HOG descriptors from grayscale face images.
- Train a multiclass SVM classifier.
- Optimize hyperparameters using stratified cross-validation.
- Evaluate the model with class-wise and macro/weighted metrics.
- Package the trained model and metadata for inference.
- Maintain reusable source modules and automated tests.

This is a **closed-set classification** task: the model predicts one of the seven identities learned during training. It is not an open-set face recognition system and does not detect or reject unknown people.

## 2. Dataset

Dataset: [Labeled Faces in the Wild (LFW)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_people.html), loaded with `sklearn.datasets.fetch_lfw_people`.

| Property | Value |
|---|---:|
| Minimum images per identity | 70 |
| Total images | 1,288 |
| Number of identities | 7 |
| Image size | 62 × 47 pixels |
| Image format | Grayscale |
| Train/test split | 80% / 20% |
| Stratification | Yes |
| Random state | 42 |
| Training samples | 1,030 |
| Test samples | 258 |

The dataset is imbalanced. George W. Bush represents approximately 41.15% of the samples, while Hugo Chavez represents approximately 5.51%. Macro-averaged metrics are therefore important because they give each identity equal weight.

### Data split

The dataset is split once using `train_test_split(..., stratify=labels, random_state=42)`. Hyperparameter selection is performed using cross-validation on the training partition. The test partition is held out for final evaluation and must not be used to select parameters or decision thresholds.

The split is image-stratified, not person-disjoint: each of the seven known identities can occur in both training and test sets. This matches closed-set identity classification.

## 3. Method

### 3.1 HOG feature extraction

HOG represents local image gradients using orientation histograms. The current configuration is:

| Parameter | Value |
|---|---|
| Orientations | 9 |
| Pixels per cell | 8 × 8 |
| Cells per block | 2 × 2 |
| Block normalization | L2-Hys |
| Feature vector length | 864 |

Each 62 × 47 image produces an 864-dimensional feature vector.

### 3.2 SVM classifier

The optimized classifier is an RBF-kernel SVM:

| Parameter | Selected value |
|---|---|
| Kernel | RBF |
| C | 10 |
| Gamma | scale |
| Feature scaler | passthrough (no StandardScaler) |

### 3.3 Hyperparameter optimization

GridSearchCV evaluated 40 parameter combinations with 5-fold StratifiedKFold cross-validation (200 fits). The search compared linear and RBF kernels, multiple C and gamma values, and optional StandardScaler preprocessing.

The selection metric was Macro F1. Best cross-validation Macro F1: **0.8521**.

The best configuration also had a training Macro F1 of 1.0 during cross-validation. The gap between training and validation scores is a warning sign of possible overfitting; it should be considered when interpreting results.

## 4. Evaluation results

The following metrics were calculated on the held-out test set of 258 images.

### Baseline vs optimized model

| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| Accuracy | 86.82% | 93.02% | +6.20 pp |
| Macro Precision | 84.12% | 95.36% | +11.24 pp |
| Macro Recall | 83.55% | 88.26% | +4.71 pp |
| Macro F1 | 83.62% | 91.12% | +7.50 pp |
| Weighted Precision | 86.69% | 93.34% | +6.65 pp |
| Weighted Recall | 86.82% | 93.02% | +6.20 pp |
| Weighted F1 | 86.64% | 92.80% | +6.16 pp |

*pp = percentage points.*

### Per-class optimized results

| Identity | Precision | Recall | F1-score | Test samples |
|---|---:|---:|---:|---:|
| Ariel Sharon | 100.00% | 100.00% | 100.00% | 16 |
| Colin Powell | 95.83% | 97.87% | 96.84% | 47 |
| Donald Rumsfeld | 95.45% | 87.50% | 91.30% | 24 |
| George W. Bush | 89.74% | 99.06% | 94.17% | 106 |
| Gerhard Schroeder | 90.48% | 86.36% | 88.37% | 22 |
| Hugo Chavez | 100.00% | 64.29% | 78.26% | 14 |
| Tony Blair | 96.00% | 82.76% | 88.89% | 29 |

There are 240 correct predictions and 18 incorrect predictions. The main weakness is recall for Hugo Chavez (9/14 correctly classified), followed by Tony Blair and Gerhard Schroeder. High precision for Hugo Chavez does not mean the model finds most Hugo Chavez images: it predicts that class conservatively, producing low recall.

### Current conclusion

The optimized model exceeds 90% for test accuracy, Macro Precision, and Macro F1. However, **Macro Recall is 88.26%**, below the 90% target. The project reports this limitation explicitly rather than claiming that every metric meets the requirement.

## 5. Project structure

```text
Face-Recognition-HOG-SVM/
├── notebooks/
│   └── 01_face_recognition_hog_svm.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── model.py
│   └── prediction.py
├── models/
│   ├── svm_hog_optimized.joblib
│   └── model_metadata.json
├── reports/
│   ├── figures/
│   └── evaluation_results/
├── tests/
│   ├── test_feature_extraction.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_prediction.py
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## 6. Installation

Use Python and PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

If PowerShell blocks environment activation, run the commands with the Python executable from the environment directly, or use Command Prompt activation.

## 7. Run automated tests

```powershell
python -m pytest -v
```

Current local verification: **25 tests passed**. Tests cover HOG extraction, input validation, dataset splitting, model configuration, packaged-model loading, and prediction validation.

## 8. Run inference

The packaged model expects a grayscale face image with the same 62 × 47 dimensions and preprocessing assumptions used during training.

Example from the repository root:

```python
import json
import joblib
import numpy as np

from src.prediction import predict_face

model = joblib.load("models/svm_hog_optimized.joblib")

with open("models/model_metadata.json", encoding="utf-8-sig") as file:
    metadata = json.load(file)

class_names = metadata["dataset_config"]["class_names"]

# Replace this placeholder with a real, preprocessed 62 x 47 face image.
face_image = np.zeros((62, 47), dtype=np.float32)

prediction = predict_face(face_image, model, class_names)
print("Predicted identity:", prediction)
```

The zero-valued image above is only a smoke-test input. It is not a meaningful face-recognition example. A real input must be a cropped, aligned grayscale face image prepared consistently with the LFW data.

## 9. How to improve Macro Recall toward 90%

The current model was selected using Macro F1, not Macro Recall. The next experiment should be conducted **using training data only**, while keeping the test set untouched.

Recommended experimental sequence:

1. **Establish a cross-validation baseline for all metrics.** Use the same stratified folds to record Macro Precision, Macro Recall, and Macro F1 for each candidate. Do not compare candidates using test-set results.
2. **Evaluate class weighting.** Compare `class_weight=None`, `class_weight="balanced"`, and carefully chosen class weights. This may help under-represented identities such as Hugo Chavez, but can reduce precision or increase false positives.
3. **Change the model-selection objective.** Compare candidates selected by `recall_macro` with candidates selected by `f1_macro`. Prefer a multi-metric search that reports all three macro metrics, and choose only among candidates that satisfy the required constraints on cross-validation results.
4. **Search HOG configurations.** Evaluate a controlled set of orientations, pixels-per-cell, and cells-per-block values. Recompute feature vectors consistently for every split; never fit or tune using the held-out test set.
5. **Inspect out-of-fold errors.** Review which identities are confused and whether the problem comes from pose, lighting, image quality, or similar appearance. Any threshold adjustment must be learned from training-only out-of-fold predictions.
6. **Confirm the final candidate once.** After all design choices are frozen, evaluate the selected model on the held-out test set. Report Precision, Recall, and F1 independently, including per-class values.

A 90% Macro Recall result cannot be guaranteed. The test set contains only 14 Hugo Chavez images, so one additional correct or incorrect prediction changes that class's recall by about 7.14 percentage points. This makes the estimate sensitive to a small number of examples. If the requirement is strict, consider a larger and more balanced dataset and an additional independent evaluation set.

## 10. Limitations and responsible use

- The system classifies only the seven identities represented in the training dataset.
- It does not include a face detector, face alignment stage, liveness check, or unknown-person rejection.
- LFW images are small and vary in pose, lighting, and quality.
- The dataset is imbalanced and the current Macro Recall is below the 90% target.
- Face images are sensitive biometric data. Use the system only with appropriate authorization, consent, and privacy safeguards.

## 11. Reproducibility

The experiment used random state 42. The Colab training environment recorded Python 3.13.18, NumPy 2.4.6, scikit-learn 1.6.1, scikit-image 0.25.2, and joblib 1.6.0. The local automated tests were run separately on Windows 11 with Python 3.12.10 and pytest 9.1.1.

Model configuration and evaluation metadata are stored in `models/model_metadata.json`.
