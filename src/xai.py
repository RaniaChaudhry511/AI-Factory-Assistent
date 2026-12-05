"""Model inference and explanations for factory assistance."""

import json
import warnings
from pathlib import Path
from typing import Dict, Optional

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sensor_random_forest.joblib"
SCALER_PATH = ROOT / "models" / "sensor_scaler.joblib"
OUTPUT_DIR = ROOT / "outputs"

# Role A: sensor failure prediction and SHAP explanations.
FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "temp_diff",
    "power",
    "Type_H",
    "Type_L",
    "Type_M",
    "tool_wear_band_Low",
    "tool_wear_band_Medium",
    "tool_wear_band_High",
]
RAW_INPUT_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type",
]
CONTINUOUS_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "temp_diff",
    "power",
]
TYPE_COLUMNS = {"H": "Type_H", "L": "Type_L", "M": "Type_M"}


def _load_sensor_artifacts():
    """Load and validate the saved Random Forest and Stage 1 scaler."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Random Forest model not found: {MODEL_PATH}")
    if not SCALER_PATH.is_file():
        raise FileNotFoundError(f"Sensor scaler not found: {SCALER_PATH}")

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    if list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError(
            "Saved Random Forest feature order does not match Stage 2 FEATURE_COLUMNS."
        )
    if list(model.classes_) != [0, 1]:
        raise ValueError("Saved Random Forest must contain binary classes [0, 1].")
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"Expected StandardScaler at {SCALER_PATH}.")
    if not hasattr(scaler, "feature_names_in_"):
        raise ValueError("Saved scaler does not contain its fitted feature names.")
    if not set(CONTINUOUS_COLUMNS).issubset(set(scaler.feature_names_in_)):
        raise ValueError("Saved scaler is missing one or more continuous model features.")
    return model, scaler


def _prepare_features(
    input_dict: Dict[str, object],
    scaler: StandardScaler,
) -> pd.DataFrame:
    """Engineer and scale the raw sensor inputs in the saved model's feature order."""
    missing = set(RAW_INPUT_COLUMNS).difference(input_dict)
    if missing:
        raise ValueError(f"Missing raw sensor inputs: {sorted(missing)}")

    raw_values = {}
    for column in RAW_INPUT_COLUMNS[:-1]:
        try:
            value = float(input_dict[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{column} must be a numeric sensor value.") from exc
        if not np.isfinite(value):
            raise ValueError(f"{column} must be finite.")
        raw_values[column] = value

    machine_type = str(input_dict["Type"]).strip().upper()
    if machine_type not in TYPE_COLUMNS:
        raise ValueError("Type must be one of 'L', 'M', or 'H'.")

    raw_values["temp_diff"] = (
        raw_values["Process temperature [K]"] - raw_values["Air temperature [K]"]
    )
    raw_values["power"] = (
        raw_values["Torque [Nm]"] * raw_values["Rotational speed [rpm]"]
    )

    wear = raw_values["Tool wear [min]"]
    wear_band = "Low" if wear <= 100 else ("Medium" if wear <= 200 else "High")
    row = dict(raw_values)
    row.update(
        {
            column: int(type_value == machine_type)
            for type_value, column in TYPE_COLUMNS.items()
        }
    )
    row.update(
        {
            "tool_wear_band_Low": int(wear_band == "Low"),
            "tool_wear_band_Medium": int(wear_band == "Medium"),
            "tool_wear_band_High": int(wear_band == "High"),
        }
    )
    features = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    scaler_columns = [str(column) for column in scaler.feature_names_in_]
    scaler_input = pd.DataFrame(index=features.index, columns=scaler_columns, dtype=float)
    for index, column in enumerate(scaler_columns):
        if column in features.columns:
            scaler_input[column] = features[column].astype(float)
        else:
            # A training-mean placeholder is neutral after scaling and is not a model feature.
            scaler_input[column] = float(scaler.mean_[index])

    scaled = scaler.transform(scaler_input)
    scaled_frame = pd.DataFrame(scaled, columns=scaler_columns, index=features.index)
    for column in CONTINUOUS_COLUMNS:
        features[column] = scaled_frame[column]

    return features[FEATURE_COLUMNS]


def _positive_class_shap_values(explainer, features: pd.DataFrame) -> np.ndarray:
    """Return class-1 SHAP values across supported SHAP output shapes."""
    values = explainer.shap_values(features)
    if isinstance(values, list):
        if len(values) < 2:
            raise ValueError("TreeExplainer did not return the failure-class values.")
        values = values[1]
    else:
        values = np.asarray(values)
        if values.ndim == 3:
            if values.shape[-1] == 2:
                values = values[:, :, 1]
            elif values.shape[0] == 2:
                values = values[1]
            else:
                raise ValueError(f"Unexpected SHAP output shape: {values.shape}.")
    values = np.asarray(values, dtype=float)
    if values.shape != (len(features), len(FEATURE_COLUMNS)):
        raise ValueError(f"Unexpected SHAP output shape: {values.shape}.")
    return values


def _positive_class_base_value(explainer) -> float:
    """Return TreeExplainer's expected value for the positive failure class."""
    base_value = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if len(base_value) > 1:
        return float(base_value[1])
    return float(base_value[0])


def _top_features(values: np.ndarray) -> list:
    """Select the three features with the largest absolute SHAP contribution."""
    indices = np.argsort(np.abs(values))[::-1][:3]
    return [FEATURE_COLUMNS[index] for index in indices]


def _fallback_top_features(model) -> list:
    """Select three globally important features when a local SHAP explanation fails."""
    indices = np.argsort(model.feature_importances_)[::-1][:3]
    return [FEATURE_COLUMNS[index] for index in indices]


def predict_failure(input_dict: Dict[str, object]) -> Dict[str, object]:
    """Predict failure probability and return the three strongest SHAP factors."""
    model, scaler = _load_sensor_artifacts()
    features = _prepare_features(input_dict, scaler)
    failure_prob = float(model.predict_proba(features)[0, 1])

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = _positive_class_shap_values(explainer, features)[0]
        top_risk_factors = _top_features(shap_values)
    except Exception as exc:
        warnings.warn(
            f"SHAP failed ({type(exc).__name__}: {exc}); using Random Forest "
            "feature_importances_ for top factors.",
            RuntimeWarning,
            stacklevel=2,
        )
        top_risk_factors = _fallback_top_features(model)

    return {
        "failure_prob": failure_prob,
        "top_risk_factors": top_risk_factors,
    }


def _summary_sentence(
    shap_values: Optional[np.ndarray],
    fallback: bool,
    model,
) -> str:
    """Write a plain-English sentence based on SHAP or explicit global fallback."""
    if fallback or shap_values is None:
        top = _fallback_top_features(model)
        readable = ", ".join(feature.replace("_", " ") for feature in top)
        return (
            f"Random Forest global feature importances rank {readable} highest; "
            "SHAP was unavailable, so this is not a sample-specific explanation."
        )

    top = _top_features(shap_values)
    descriptions = []
    for feature in top:
        contribution = float(shap_values[FEATURE_COLUMNS.index(feature)])
        direction = "increases" if contribution >= 0 else "decreases"
        descriptions.append(f"{feature.replace('_', ' ')} {direction} failure risk")
    return (
        f"For this reading, SHAP identifies {descriptions[0]}, "
        f"{descriptions[1]}, and {descriptions[2]} as the strongest factors."
    )


def _save_importance_fallback(
    model,
    failure_prob: float,
) -> None:
    """Save clearly labeled global feature-importance fallback plots."""
    importances = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(importances)
    names = [FEATURE_COLUMNS[index] for index in order]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(names, importances[order], color="steelblue")
    ax.set(
        title="Random Forest global feature importances (SHAP fallback)",
        xlabel="Feature importance",
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "shap_global.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(names, importances[order], color="darkorange")
    ax.set_title(
        "Global feature-importance fallback; "
        f"sample failure probability={failure_prob:.3f} "
        "(not a local explanation)"
    )
    ax.set_xlabel("Global feature importance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "shap_single.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_shap_artifacts(input_dict: Dict[str, object]) -> Dict[str, object]:
    """Save global and single-prediction SHAP plots plus a plain-English summary."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, scaler = _load_sensor_artifacts()
    sample_features = _prepare_features(input_dict, scaler)
    failure_prob = float(model.predict_proba(sample_features)[0, 1])

    train_path = ROOT / "data" / "processed" / "train.csv"
    if not train_path.is_file():
        raise FileNotFoundError(f"Stage 1 training split not found: {train_path}")
    train = pd.read_csv(train_path)
    missing = set(FEATURE_COLUMNS).difference(train.columns)
    if missing:
        raise ValueError(f"Training split is missing features: {sorted(missing)}")
    # Bound TreeExplainer work on a laptop while keeping a reproducible training sample.
    background = train[FEATURE_COLUMNS].sample(
        n=min(500, len(train)),
        random_state=42,
    )

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        global_values = _positive_class_shap_values(explainer, background)
        local_values = _positive_class_shap_values(explainer, sample_features)[0]
        base_value = _positive_class_base_value(explainer)

        plt.figure(figsize=(9, 6))
        shap.summary_plot(
            global_values,
            background,
            plot_type="bar",
            max_display=len(FEATURE_COLUMNS),
            show=False,
        )
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "shap_global.png", dpi=150, bbox_inches="tight")
        plt.close()

        explanation = shap.Explanation(
            values=local_values,
            base_values=base_value,
            data=sample_features.iloc[0].to_numpy(),
            feature_names=FEATURE_COLUMNS,
        )
        shap.plots.waterfall(explanation, max_display=len(FEATURE_COLUMNS), show=False)
        plt.gcf().set_size_inches(10, 7)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "shap_single.png", dpi=150, bbox_inches="tight")
        plt.close()
        summary = _summary_sentence(local_values, False, model)
        fallback = False
    except Exception as exc:
        warnings.warn(
            f"TreeExplainer or SHAP plotting failed ({type(exc).__name__}: {exc}); "
            "saving Random Forest feature_importances_ fallback plots.",
            RuntimeWarning,
            stacklevel=2,
        )
        _save_importance_fallback(model, failure_prob)
        summary = _summary_sentence(None, True, model)
        fallback = True

    summary_path = OUTPUT_DIR / "shap_summary.txt"
    summary_path.write_text(summary + "\n", encoding="utf-8")
    return {
        "failure_prob": failure_prob,
        "summary": summary,
        "fallback_used": fallback,
        "files": [
            str(OUTPUT_DIR / "shap_global.png"),
            str(OUTPUT_DIR / "shap_single.png"),
            str(summary_path),
        ],
    }


def _sample_input_from_test() -> Dict[str, object]:
    """Build a raw-unit example from the first row of the saved test split."""
    test_path = ROOT / "data" / "processed" / "test.csv"
    test = pd.read_csv(test_path)
    model, scaler = _load_sensor_artifacts()
    del model
    scaler_columns = [str(column) for column in scaler.feature_names_in_]
    missing = set(scaler_columns + ["Type_H", "Type_L", "Type_M"]).difference(test.columns)
    if missing:
        raise ValueError(f"Test split is missing sample columns: {sorted(missing)}")
    raw_continuous = pd.DataFrame(
        scaler.inverse_transform(test[scaler_columns]),
        columns=scaler_columns,
    )
    row = raw_continuous.iloc[0]
    type_column = next(
        column for column in ("Type_H", "Type_L", "Type_M") if int(test.iloc[0][column]) == 1
    )
    return {
        "Air temperature [K]": float(row["Air temperature [K]"]),
        "Process temperature [K]": float(row["Process temperature [K]"]),
        "Rotational speed [rpm]": float(row["Rotational speed [rpm]"]),
        "Torque [Nm]": float(row["Torque [Nm]"]),
        "Tool wear [min]": float(row["Tool wear [min]"]),
        "Type": type_column.removeprefix("Type_"),
    }


if __name__ == "__main__":
    example = _sample_input_from_test()
    prediction = predict_failure(example)
    artifacts = generate_shap_artifacts(example)
    print("Sample raw input:")
    print(json.dumps(example, indent=2))
    print("predict_failure output:")
    print(json.dumps(prediction, indent=2))
    print(f"Explanation summary: {artifacts['summary']}")
    print(f"SHAP fallback used: {artifacts['fallback_used']}")
    print("Saved files:")
    for path in artifacts["files"]:
        print(f"  {Path(path).relative_to(ROOT)}")


# Role B: product-image Grad-CAM explanations will be added in this separate section.
