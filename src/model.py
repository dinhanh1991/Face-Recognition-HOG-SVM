"""
SVM model module.

Responsible for creating, configuring and optimizing
Support Vector Machine classifiers.
"""

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42

BEST_MODEL_CONFIG = {
    "kernel": "rbf",
    "C": 10,
    "gamma": "scale",
}


def create_svm_model(
    kernel: str = "rbf",
    C: float = 10,
    gamma: str = "scale",
) -> SVC:
    """Create an SVM classifier with the supplied configuration."""
    return SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        random_state=RANDOM_STATE,
    )


def create_model_pipeline() -> Pipeline:
    """
    Create the pipeline used for hyperparameter optimization.

    StandardScaler is evaluated as an optional preprocessing step.
    """
    return Pipeline([
        ("scaler", "passthrough"),
        ("svm", SVC(random_state=RANDOM_STATE)),
    ])


def create_parameter_grid() -> list[dict]:
    """Return the parameter combinations evaluated by GridSearchCV."""
    return [
        {
            "scaler": ["passthrough", StandardScaler()],
            "svm__kernel": ["linear"],
            "svm__C": [0.1, 1, 10, 100],
        },
        {
            "scaler": ["passthrough", StandardScaler()],
            "svm__kernel": ["rbf"],
            "svm__C": [0.1, 1, 10, 100],
            "svm__gamma": ["scale", "auto", 0.001, 0.01],
        },
    ]


def optimize_svm(
    X_train,
    y_train,
    cv_splits: int = 5,
    n_jobs: int = -1,
) -> GridSearchCV:
    """Optimize SVM hyperparameters using stratified cross-validation."""
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2.")

    cv_strategy = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    grid_search = GridSearchCV(
        estimator=create_model_pipeline(),
        param_grid=create_parameter_grid(),
        scoring="f1_macro",
        cv=cv_strategy,
        n_jobs=n_jobs,
        verbose=1,
        refit=True,
        return_train_score=True,
    )

    grid_search.fit(X_train, y_train)
    return grid_search
