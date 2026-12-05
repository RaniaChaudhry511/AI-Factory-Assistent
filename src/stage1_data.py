"""Stage 1: prepare and explore AI4I sensor data."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SCALE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "temp_diff",
    "power",
    "installed_year",
]
TARGET = "Machine failure"
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLUMNS = ["UDI", "Product ID"]
SPLIT_COUNTS = {"train": 7000, "val": 1500, "test": 1500}


def _print_quality_report(frame: pd.DataFrame, label: str) -> None:
    """Print compact null, duplicate, and dtype counts for a dataframe."""
    dtype_counts = frame.dtypes.astype(str).value_counts().sort_index().to_dict()
    print(
        f"{label}: null_cells={int(frame.isna().sum().sum())}, "
        f"columns_with_nulls={int(frame.isna().any().sum())}, "
        f"duplicate_rows={int(frame.duplicated().sum())}, "
        f"dtype_counts={dtype_counts}"
    )
    print(f"{label} dtypes by column: {frame.dtypes.astype(str).to_dict()}")


def _save_eda_plots(frame: pd.DataFrame, output_dir: Path) -> Tuple[Path, ...]:
    """Save four core EDA plots and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    failure_counts = frame[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Normal", "Failure"], failure_counts.reindex([0, 1]).values)
    ax.set(title="Machine failure counts", ylabel="Rows")
    fig.tight_layout()
    path = output_dir / "sensor_failure_counts.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    type_failure_rate = frame.groupby("Type", observed=False)[TARGET].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(type_failure_rate.index.astype(str), type_failure_rate.values)
    ax.set(title="Failure rate by product type", xlabel="Type", ylabel="Failure rate")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    path = output_dir / "sensor_failure_by_type.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    torque_values = [
        frame.loc[frame[TARGET] == label, "Torque [Nm]"].to_numpy()
        for label in (0, 1)
    ]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(torque_values, showfliers=True)
    ax.set_xticks([1, 2], ["Normal", "Failure"])
    ax.set(title="Torque by machine failure", ylabel="Torque [Nm]")
    fig.tight_layout()
    path = output_dir / "sensor_torque_by_failure.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    correlation_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "temp_diff",
        "power",
        TARGET,
    ]
    correlation = frame[correlation_columns].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation_columns)), correlation_columns, rotation=65, ha="right")
    ax.set_yticks(range(len(correlation_columns)), correlation_columns)
    ax.set_title("Sensor feature correlation")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    path = output_dir / "sensor_correlation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    return tuple(paths)


def _split_and_scale(
    frame: pd.DataFrame,
) -> Tuple[Dict[str, pd.DataFrame], StandardScaler]:
    """Create stratified 70/15/15 splits and scale continuous columns on train only."""
    train, remainder = train_test_split(
        frame,
        test_size=0.30,
        random_state=42,
        stratify=frame[TARGET],
    )
    val, test = train_test_split(
        remainder,
        test_size=0.50,
        random_state=42,
        stratify=remainder[TARGET],
    )
    splits = {
        "train": train.copy(),
        "val": val.copy(),
        "test": test.copy(),
    }

    scaler = StandardScaler()
    scaler.fit(splits["train"][SCALE_COLUMNS])
    train_values = splits["train"][SCALE_COLUMNS]
    if not np.allclose(scaler.mean_, train_values.mean().to_numpy()):
        raise AssertionError("Scaler means do not match unscaled train features.")
    if not np.allclose(scaler.scale_, train_values.std(ddof=0).to_numpy()):
        raise AssertionError("Scaler scales do not match unscaled train features.")
    for split in splits.values():
        scaled_values = scaler.transform(split[SCALE_COLUMNS])
        for index, column in enumerate(SCALE_COLUMNS):
            split[column] = scaled_values[:, index]

    return splits, scaler


def validate_saved_splits(processed_dir: Path) -> Dict[str, float]:
    """Check saved split sizes, target stratification, Type encoding, and scaled values."""
    splits = {
        name: pd.read_csv(processed_dir / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    type_columns = [column for column in splits["train"] if column.startswith("Type_")]
    if not type_columns:
        raise AssertionError("One-hot Type columns are missing from saved splits.")

    rates = {}
    forbidden_columns = set(ID_COLUMNS + LEAKAGE_COLUMNS + ["machine_id"])
    for name, frame in splits.items():
        if len(frame) != SPLIT_COUNTS[name]:
            raise AssertionError(
                f"{name} has {len(frame)} rows; expected {SPLIT_COUNTS[name]}."
            )
        present_forbidden = forbidden_columns.intersection(frame.columns)
        if present_forbidden:
            raise AssertionError(
                f"{name} contains ID or leakage columns: {sorted(present_forbidden)}."
            )
        if frame.isna().any().any():
            raise AssertionError(f"{name} contains null values.")
        if not np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all():
            raise AssertionError(f"{name} contains non-finite numeric values.")
        if not frame[type_columns].sum(axis=1).eq(1).all():
            raise AssertionError(f"{name} has invalid one-hot Type rows.")
        rates[name] = float(frame[TARGET].mean())

    if sum(map(len, splits.values())) != 10000:
        raise AssertionError("Saved split row counts do not total 10,000.")
    overall_rate = sum(frame[TARGET].sum() for frame in splits.values()) / 10000
    if max(abs(rate - overall_rate) for rate in rates.values()) > 0.005:
        raise AssertionError("Split failure rates are not sufficiently stratified.")
    if not np.allclose(splits["train"][SCALE_COLUMNS].mean().to_numpy(), 0, atol=1e-8):
        raise AssertionError("Train continuous features are not centered by the scaler.")

    return rates


def run_pipeline(root: Optional[Path] = None) -> Dict[str, object]:
    """Run Stage 1 cleaning, EDA, split/scaling, exports, and validation."""
    project_root = Path(root).resolve() if root else ROOT
    data_dir = project_root / "data"
    processed_dir = data_dir / "processed"
    output_dir = project_root / "outputs"
    models_dir = project_root / "models"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_dir / "ai4i2020.csv")
    machine_info = pd.read_csv(data_dir / "machine_info.csv")
    original_columns = list(raw.columns)
    shape_before = raw.shape
    print(f"Shape before cleaning: {shape_before}")
    _print_quality_report(raw, "Raw AI4I")

    # This requested synthetic key joins the otherwise unlinked machine metadata.
    raw["machine_id"] = [
        "M-" + str((i % 20) + 1).zfill(2) for i in range(len(raw))
    ]
    print(
        "Merge keys before merge: "
        f"AI4I rows={len(raw)}, unique machine_id={raw['machine_id'].nunique()}, "
        f"counts={raw['machine_id'].value_counts().sort_index().to_dict()}"
    )
    print(
        "machine_info keys before merge: "
        f"rows={len(machine_info)}, unique machine_id="
        f"{machine_info['machine_id'].nunique()}, "
        f"counts={machine_info['machine_id'].value_counts().sort_index().to_dict()}"
    )
    merged = raw.merge(
        machine_info,
        on="machine_id",
        how="left",
        validate="many_to_one",
        indicator="_merge_status",
    )
    merge_counts = merged["_merge_status"].value_counts().to_dict()
    print(
        "Merge keys after merge: "
        f"rows={len(merged)}, unique machine_id={merged['machine_id'].nunique()}, "
        f"row match counts={merge_counts}, "
        f"counts={merged['machine_id'].value_counts().sort_index().to_dict()}"
    )

    rows_before_drop = len(merged)
    merged = merged.drop_duplicates(subset=original_columns)
    merged = merged.dropna().copy()
    rows_removed = rows_before_drop - len(merged)
    merged = merged.drop(columns=["_merge_status"])

    # IDs identify records, while these derived failure-mode flags leak the target.
    merged = merged.drop(columns=ID_COLUMNS + LEAKAGE_COLUMNS)
    merged["temp_diff"] = (
        merged["Process temperature [K]"] - merged["Air temperature [K]"]
    )
    merged["power"] = (
        merged["Torque [Nm]"] * merged["Rotational speed [rpm]"]
    )
    # Conventional 100/200 minute bands make tool wear easy to review.
    merged["tool_wear_band"] = pd.cut(
        merged["Tool wear [min]"],
        bins=[-np.inf, 100, 200, np.inf],
        labels=["Low", "Medium", "High"],
    )

    failed_torque = merged.loc[merged[TARGET] == 1, "Torque [Nm]"]
    normal_torque = merged.loc[merged[TARGET] == 0, "Torque [Nm]"]
    ttest = ttest_ind(failed_torque, normal_torque, equal_var=False)
    print(
        "Welch torque t-test (failed vs normal): "
        f"statistic={ttest.statistic:.6f}, p_value={ttest.pvalue:.12g}"
    )

    numeric_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "temp_diff",
        "power",
        "installed_year",
    ]
    outlier_counts = {}
    for column in numeric_features:
        q1 = merged[column].quantile(0.25)
        q3 = merged[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_counts[column] = int(
            ((merged[column] < lower) | (merged[column] > upper)).sum()
        )
    print(f"IQR outlier counts (retained): {outlier_counts}")
    print(
        "IQR justification: retain sensor extremes because they may be meaningful "
        "failure precursors; report rather than discard them."
    )

    # Encode all categorical metadata so the saved feature matrices are numeric.
    cleaned = pd.get_dummies(
        merged.drop(columns=["machine_id"]),
        columns=["Type", "line", "location", "tool_wear_band"],
        dtype=int,
    )
    shape_after = cleaned.shape
    print(f"Rows removed for duplicate records or missing merged values: {rows_removed}")
    print(f"Shape after cleaning: {shape_after}")
    _print_quality_report(cleaned, "Cleaned AI4I")

    describe_path = processed_dir / "sensor_describe.csv"
    correlation_path = processed_dir / "sensor_correlations.csv"
    outlier_path = processed_dir / "sensor_iqr_outliers.csv"
    cleaned.describe().transpose().to_csv(describe_path)
    cleaned.corr(numeric_only=True).to_csv(correlation_path)
    pd.Series(outlier_counts, name="iqr_outlier_rows").to_csv(outlier_path)

    plot_paths = _save_eda_plots(merged, output_dir)
    print(f"Saved plots: {[str(path.relative_to(project_root)) for path in plot_paths]}")

    splits, scaler = _split_and_scale(cleaned)
    split_paths = []
    split_summary = {}
    for name, frame in splits.items():
        path = processed_dir / f"{name}.csv"
        frame.to_csv(path, index=False, float_format="%.12g")
        split_paths.append(path)
        split_summary[name] = {
            "rows": len(frame),
            "failures": int(frame[TARGET].sum()),
            "failure_rate": float(frame[TARGET].mean()),
        }
        print(
            f"{name}: rows={len(frame)}, failures={int(frame[TARGET].sum())}, "
            f"failure_rate={frame[TARGET].mean():.6%}"
        )

    scaler_path = models_dir / "sensor_scaler.joblib"
    joblib.dump(scaler, scaler_path)
    validation_rates = validate_saved_splits(processed_dir)
    print(
        "VALIDATION CHECK: PASS - 70/15/15 row counts, finite values, no nulls, "
        "one-hot Type, and train-only scaling verified."
    )

    data_note = processed_dir / "DATA_NOTE.md"
    data_note.write_text(
        "\n".join(
            [
                "# Stage 1 sensor data note",
                "",
                f"- Source: `data/ai4i2020.csv` ({shape_before[0]} rows) and "
                "`data/machine_info.csv`.",
                "- A cyclic synthetic `machine_id` (M-01 through M-20) was added "
                "as requested; this is not a real AI4I machine assignment.",
                f"- Machine-info merge matched {merge_counts.get('both', 0)} rows; "
                f"{merge_counts.get('left_only', 0)} rows were unmatched.",
                f"- Removed rows: {rows_removed}; cleaned shape: {shape_after}.",
                "- Dropped `UDI` and `Product ID` as identifiers; dropped `TWF`, "
                "`HDF`, `PWF`, `OSF`, and `RNF` because these failure-mode flags "
                "leak information about the target.",
                "- Added `temp_diff`, `power`, and tool-wear bands "
                "(Low <= 100, Medium <= 200, High > 200 minutes); categorical "
                "features, including `Type`, were one-hot encoded.",
                "- IQR outliers use the 1.5*IQR rule and were retained because "
                "extreme sensor readings may be failure precursors.",
                "- Split: stratified on `Machine failure`, 70/15/15, random_state=42. "
                "The StandardScaler was fitted only on train continuous features.",
                "- No model was trained in Stage 1. Later models should not treat "
                "the synthetic machine assignment as real operational metadata.",
                "",
                "## Split summary",
                "",
                "| Split | Rows | Failures | Failure rate |",
                "|---|---:|---:|---:|",
            ]
            + [
                f"| {name} | {values['rows']} | {values['failures']} | "
                f"{values['failure_rate']:.6%} |"
                for name, values in split_summary.items()
            ]
            + [
                "",
                "## Outputs",
                "",
                *[f"- `{path.relative_to(project_root)}`" for path in split_paths],
                f"- `{scaler_path.relative_to(project_root)}`",
                f"- `{describe_path.relative_to(project_root)}`",
                f"- `{correlation_path.relative_to(project_root)}`",
                f"- `{outlier_path.relative_to(project_root)}`",
                *[f"- `{path.relative_to(project_root)}`" for path in plot_paths],
                "",
                f"Validation: passed; split failure rates were {validation_rates}.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    saved_files = [
        *split_paths,
        scaler_path,
        describe_path,
        correlation_path,
        outlier_path,
        *plot_paths,
        data_note,
    ]
    print("Saved files:")
    for path in saved_files:
        print(f"  {path.relative_to(project_root)}")

    return {
        "shape_before": shape_before,
        "shape_after": shape_after,
        "merge_counts": merge_counts,
        "split_summary": split_summary,
        "ttest_pvalue": float(ttest.pvalue),
        "saved_files": [str(path) for path in saved_files],
        "validation": "PASS",
    }


if __name__ == "__main__":
    run_pipeline()
