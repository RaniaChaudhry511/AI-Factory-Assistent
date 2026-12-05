# SmartFactory Assistant

## Stage 1 - Sensor data and EDA

Run the Stage 1 pipeline from the project root:

```powershell
python src/stage1_data.py
```

The pipeline reads `data/ai4i2020.csv` and `data/machine_info.csv`, reports data
quality, merges machine metadata, engineers sensor features, saves EDA plots and
tables, and writes stratified train/validation/test CSVs under `data/processed/`.
The matching notebook is `notebooks/01_sensor_ml.ipynb`.

### Dataset and preprocessing choices

- The AI4I source has 10,000 rows. `UDI` and `Product ID` are identifiers and are
  removed. `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are failure-mode indicators
  derived from failure conditions, so they are excluded to avoid target leakage.
- Per the project specification, `machine_id` is generated cyclically from
  `M-01` to `M-20` and used to join `machine_info.csv`. AI4I does not supply a
  genuine machine assignment; this synthetic key is removed from model features,
  and the metadata relationship should not be interpreted as real factory data.
- `temp_diff` is process temperature minus air temperature; `power` is torque
  times rotational speed. Tool wear uses Low (<=100 min), Medium (>100 and <=200 min),
  and High (>200 min) bands. `Type` and other categorical features are
  one-hot encoded.
- IQR outliers use the 1.5*IQR rule. They are reported, not removed, because
  extreme sensor readings may be useful failure precursors.
- Splits use 70/15/15 stratified by `Machine failure` with random seed 42.
  `StandardScaler` is fitted only on train continuous features and then applied
  unchanged to validation and test.
- Stage 1 trains no models. The saved scaler is available to downstream
  training/inference code. The AI4I data is highly imbalanced, so later model
  evaluation must include precision, recall, F1, ROC-AUC, and a confusion
  matrix rather than accuracy alone.

### Stage 1 outputs

- `data/processed/train.csv`, `val.csv`, `test.csv`
- `data/processed/sensor_describe.csv`, `sensor_correlations.csv`,
  `sensor_iqr_outliers.csv`, and `DATA_NOTE.md`
- `models/sensor_scaler.joblib`
- `outputs/sensor_failure_counts.png`, `sensor_failure_by_type.png`,
  `sensor_torque_by_failure.png`, and `sensor_correlation.png`

Install dependencies with `pip install -r requirements.txt`. The pipeline ends
with a validation check for split sizes, null/non-finite values, one-hot `Type`,
and train-only scaling.
