from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.model import (
    BEST_MODEL_CONFIG,
    create_svm_model,
    create_model_pipeline,
    create_parameter_grid,
)


def test_create_svm_model_uses_expected_configuration():
    model = create_svm_model()

    assert isinstance(model, SVC)
    assert model.kernel == BEST_MODEL_CONFIG["kernel"]
    assert model.C == BEST_MODEL_CONFIG["C"]
    assert model.gamma == BEST_MODEL_CONFIG["gamma"]


def test_create_svm_model_accepts_custom_configuration():
    model = create_svm_model(kernel="linear", C=1.0)

    assert model.kernel == "linear"
    assert model.C == 1.0


def test_create_model_pipeline_has_expected_steps():
    pipeline = create_model_pipeline()

    assert list(pipeline.named_steps) == ["scaler", "svm"]
    assert pipeline.named_steps["scaler"] == "passthrough"
    assert isinstance(pipeline.named_steps["svm"], SVC)


def test_parameter_grid_contains_40_combinations():
    parameter_grid = create_parameter_grid()

    number_of_combinations = sum(
        len(grid["scaler"])
        * len(grid["svm__C"])
        * len(grid.get("svm__gamma", [None]))
        for grid in parameter_grid
    )

    assert len(parameter_grid) == 2
    assert number_of_combinations == 40


def test_parameter_grid_evaluates_scaling_options():
    parameter_grid = create_parameter_grid()

    for grid in parameter_grid:
        assert "passthrough" in grid["scaler"]
        assert any(
            isinstance(scaler, StandardScaler)
            for scaler in grid["scaler"]
        )


def test_parameter_grid_evaluates_linear_and_rbf_kernels():
    parameter_grid = create_parameter_grid()

    kernels = {
        kernel
        for grid in parameter_grid
        for kernel in grid["svm__kernel"]
    }

    assert kernels == {"linear", "rbf"}
