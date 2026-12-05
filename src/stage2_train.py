"""Stage 2, Step 1: train and evaluate sensor ML baselines."""

import json
import os
from pathlib import Path
from typing import Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
TARGET = "Machine failure"
CONTINUOUS_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "temp_diff",
    "power",
]
FEATURE_COLUMNS = CONTINUOUS_FEATURES + [
    "Type_H",
    "Type_L",
    "Type_M",
    "tool_wear_band_Low",
    "tool_wear_band_Medium",
    "tool_wear_band_High",
]
RANDOM_STATE = 42
THRESHOLD = 0.5


def _is_already_scaled(train: pd.DataFrame, scaler_columns: Tuple[str, ...]) -> bool:
    """Detect Stage 1's saved train-only standardized columns to prevent double scaling."""
    values = train[list(scaler_columns)]
    return bool(
        np.allclose(values.mean().to_numpy(), 0.0, atol=1e-8)
        and np.allclose(values.std(ddof=0).to_numpy(), 1.0, atol=1e-8)
    )


def _load_and_prepare_splits(
    data_dir: Path,
    scaler_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Load Stage 1 data and apply the saved scaler to continuous columns only."""
    scaler = joblib.load(scaler_path)
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"Expected StandardScaler at {scaler_path}.")
    if not hasattr(scaler, "feature_names_in_"):
        raise ValueError("Saved scaler does not contain its fitted feature names.")

    scaler_columns = tuple(str(column) for column in scaler.feature_names_in_)
    splits = [
        pd.read_csv(data_dir / f"{name}.csv")
        for name in ("train", "val", "test")
    ]
    required = set(FEATURE_COLUMNS + [TARGET] + list(scaler_columns))
    for name, frame in zip(("train", "val", "test"), splits):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} split is missing columns: {sorted(missing)}")
        if frame[FEATURE_COLUMNS + [TARGET]].isna().any().any():
            raise ValueError(f"{name} split contains null model values.")
        if not set(frame[TARGET].unique()).issubset({0, 1}):
            raise ValueError(f"{name} target must contain only 0 and 1.")

    # Stage 1 already saved these splits scaled; never transform them twice.
    if _is_already_scaled(splits[0], scaler_columns):
        scaling_status = "reused Stage 1 train-scaled continuous columns"
    else:
        for frame in splits:
            transformed = scaler.transform(frame[list(scaler_columns)])
            for index, column in enumerate(scaler_columns):
                frame[column] = transformed[:, index]
        scaling_status = "applied saved scaler to continuous columns only"

    return splits[0], splits[1], splits[2], scaling_status


def _metrics(y_true: pd.Series, probabilities: np.ndarray) -> Dict[str, float]:
    """Calculate thresholded metrics and ROC-AUC; accuracy is intentionally omitted."""
    predictions = (probabilities >= THRESHOLD).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }


def _probabilities(model, features: pd.DataFrame) -> np.ndarray:
    """Return the model's positive-class probabilities for a feature matrix."""
    return model.predict_proba(features)[:, 1]


def _print_metrics(split_name: str, values: Dict[str, float]) -> None:
    """Print required metrics and the confusion matrix in [normal, failure] order."""
    print(
        f"{split_name}: precision={values['precision']:.4f}, "
        f"recall={values['recall']:.4f}, f1={values['f1']:.4f}, "
        f"roc_auc={values['roc_auc']:.4f}"
    )
    print(
        "confusion_matrix [[TN, FP], [FN, TP]]="
        f"[[{values['tn']}, {values['fp']}], [{values['fn']}, {values['tp']}]]"
    )


def run_training(root: Path = ROOT) -> Dict[str, object]:
    """Train two balanced classifiers, log each run, save models and test comparison."""
    project_root = Path(root).resolve()
    data_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    outputs_dir = project_root / "outputs"
    scaler_path = models_dir / "sensor_scaler.joblib"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train, val, test, scaling_status = _load_and_prepare_splits(
        data_dir,
        scaler_path,
    )
    print(f"Continuous scaling: {scaling_status}")
    print(f"Target: {TARGET}")
    print(f"Features ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}")

    x_train, y_train = train[FEATURE_COLUMNS], train[TARGET].astype(int)
    x_val, y_val = val[FEATURE_COLUMNS], val[TARGET].astype(int)
    x_test, y_test = test[FEATURE_COLUMNS], test[TARGET].astype(int)

    candidates = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    tracking_uri = (project_root / "mlruns").as_uri()
    # MLflow 3.x requires explicit opt-in to its local filesystem tracking backend.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment("SmartFactory-Stage2-Step1")
    prior_runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        output_format="list",
    )

    results = {}
    run_ids = {}
    model_paths = {
        "Logistic Regression": models_dir / "sensor_logistic_regression.joblib",
        "Random Forest": models_dir / "sensor_random_forest.joblib",
    }

    for name, model in candidates.items():
        model.fit(x_train, y_train)
        val_metrics = _metrics(y_val, _probabilities(model, x_val))
        test_metrics = _metrics(y_test, _probabilities(model, x_test))
        results[name] = {
            **{f"val_{key}": value for key, value in val_metrics.items()},
            **{f"test_{key}": value for key, value in test_metrics.items()},
        }

        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(
                {
                    "model": name,
                    "target": TARGET,
                    "features": json.dumps(FEATURE_COLUMNS),
                    "class_weight": "balanced",
                    "random_state": RANDOM_STATE,
                    "decision_threshold": THRESHOLD,
                    "split": "stratified 70/15/15",
                    "scaling": "saved Stage 1 StandardScaler on continuous features only",
                }
            )
            if name == "Logistic Regression":
                mlflow.log_params(
                    {"max_iter": model.max_iter, "solver": model.solver}
                )
            else:
                mlflow.log_params(
                    {
                        "n_estimators": model.n_estimators,
                        "max_features": model.max_features,
                    }
                )
            mlflow.log_metrics(results[name])
            trusted_types = (
                ["sklearn.tree._tree.Tree"]
                if name == "Random Forest"
                else None
            )
            mlflow.sklearn.log_model(
                model,
                name="model",
                skops_trusted_types=trusted_types,
            )
            run_ids[name] = run.info.run_id

        joblib.dump(model, model_paths[name])

    comparison = pd.DataFrame.from_dict(results, orient="index")
    comparison.index.name = "model"
    comparison_path = outputs_dir / "sensor_model_comparison.csv"
    comparison.to_csv(comparison_path)

    print(f"\nTEST METRICS (threshold={THRESHOLD}):")
    for name in candidates:
        print(f"\n{name}")
        values = {key.removeprefix("test_"): value for key, value in results[name].items()
                  if key.startswith("test_")}
        _print_metrics("test", values)

    print("\nTEST COMPARISON TABLE:")
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))

    current_runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        output_format="list",
    )
    new_run_count = len(current_runs) - len(prior_runs)
    if new_run_count != len(candidates):
        raise AssertionError(
            f"Expected {len(candidates)} new MLflow runs; found {new_run_count}."
        )
    if not all(path.is_file() for path in [*model_paths.values(), comparison_path]):
        raise AssertionError("One or more requested model or comparison files are missing.")

    saved_files = [*model_paths.values(), comparison_path, scaler_path]
    print(f"\nMLflow runs created: {new_run_count}")
    print(f"MLflow tracking store: {tracking_uri}")
    print("Saved files:")
    for path in saved_files:
        if path.is_file():
            print(f"  {path.relative_to(project_root)}")

    return {
        "comparison": comparison,
        "run_ids": run_ids,
        "scaling_status": scaling_status,
        "saved_files": [str(path) for path in saved_files if path.is_file()],
    }


if __name__ == "__main__":
    run_training()
