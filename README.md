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

## Stage 2 - Step 1: Logistic Regression and Random Forest

Run Stage 2 Step 1 after Stage 1:

```powershell
python src/stage2_train.py
```

Or run the Stage 2 section in `notebooks/01_sensor_ml.ipynb`. It loads the saved
Stage 1 splits and scaler; it does not recreate or change the split.

- Target: `Machine failure`. Features are `Air temperature [K]`,
  `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`,
  `Tool wear [min]`, `temp_diff`, `power`, `Type_H`, `Type_L`, `Type_M`,
  `tool_wear_band_Low`, `tool_wear_band_Medium`, and `tool_wear_band_High`.
- Excludes `UDI`, `Product ID`, `machine_id`, and `TWF`, `HDF`, `PWF`, `OSF`,
  `RNF`. Machine-info fields (`line`, `location`, `installed_year`) are excluded
  because the machine ID was artificially assigned cyclically and those
  corresponding values do not reflect verified machine observations.
- Logistic Regression and Random Forest both use `class_weight="balanced"`.
  The saved Stage 1 `StandardScaler` is loaded and only its continuous columns
  are transformed. Stage 1 CSVs are already scaled; the script detects this
  and avoids scaling them a second time. Categorical one-hot columns are not
  transformed.
- The fixed prediction threshold is 0.5. Both validation and test reports
  include precision, recall, F1, ROC-AUC, and confusion-matrix counts, not
  accuracy alone.
- MLflow tracks params, prefixed validation/test metrics, and scikit-learn
  model artifacts in the local file-based `SmartFactory-Stage2-Step1` experiment
  under `mlruns/`. The script opts into MLflow's local file store with
  `MLFLOW_ALLOW_FILE_STORE=true`; this does not change Windows Application
  Control policy.
- Saved models: `models/sensor_logistic_regression.joblib` and
  `models/sensor_random_forest.joblib`. The test comparison is saved to
  `outputs/sensor_model_comparison.csv`.
- The AI4I data is highly imbalanced and machine metadata is synthetic;
  performance on these splits does not establish operational factory accuracy.

### Stage 2 model comparison

Test-set results use threshold 0.5. Confusion matrices are
`[[TN, FP], [FN, TP]]`.

| Model | Execution | Precision | Recall | F1 | ROC-AUC | Confusion matrix |
|---|---|---:|---:|---:|---:|---|
| Logistic Regression | Local | 0.1982 | 0.8627 | 0.3223 | 0.9352 | `[[1271, 178], [7, 44]]` |
| Random Forest | Local | 0.8913 | 0.8039 | 0.8454 | 0.9666 | `[[1444, 5], [10, 41]]` |
| Keras ANN | Google Colab | 0.230 | 0.922 | 0.369 | 0.965 | `[[1292, 157], [4, 47]]` |

**Selected best model: Random Forest.** Its local test F1 and ROC-AUC exceed
Logistic Regression. The Keras ANN was run in Google Colab because the Windows
Application Control policy blocks TensorFlow's native runtime on this machine.
Its validation metrics are `NA` because no Colab validation results were supplied.

### Random Forest false-negative review

`outputs/sensor_false_negatives.csv` contains the first five false negatives
in test-file order (of 10 total), all Stage 1 test columns, predicted label,
failure probability, and a per-row `pattern`. Continuous values are restored
to sensor units for review. In this sample all five have tool wear above
100 minutes (112-246 min, Medium/High bands), and `temp_diff` ranges from
8.6-11.1 K. All three product types appear, so type is not a shared pattern;
these observations are descriptive, not causal.

## Stage 3 - Maintenance note NLP

Train and evaluate the urgency model, then run three inference examples:

```powershell
python src/train_nlp.py
python tests/test_nlp_samples.py
```

The pipeline uses `data/maintenance_notes.csv` (120 notes; 40 per urgency).
It makes a grouped holdout split with `GroupShuffleSplit(test_size=0.2,
random_state=42)` and uses the exact note text as the group. A lowercase
`TfidfVectorizer(ngram_range=(1, 2))` and `LogisticRegression(max_iter=1000, random_state=42)`
predict `Low`, `Medium`, or `High`. On scikit-learn versions
that still expose `multi_class`, the classifier uses `multi_class="auto"`; newer
versions removed that parameter and use their default multiclass behavior.
Preprocessing is fit on the training portion only.

The grouped split has 82 unique note groups in train and 21 in test (94 and 26
rows respectively); no note text appears in both sets. Test urgency counts are
Low=7, Medium=13, High=6. Results (confusion-matrix labels ordered Low, Medium,
High):

| Accuracy | Macro precision | Macro recall | Macro F1 | Confusion matrix |
|---:|---:|---:|---:|---|
| 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[[7, 0, 0], [0, 13, 0], [0, 0, 6]]` |

Five-fold stratified cross-validation groups identical note texts. Fold macro
F1 scores are 1.0000, 1.0000, 1.0000, 1.0000, and 0.9153; mean macro F1:
**0.9831**.

The trained TF-IDF vectorizer and classifier are saved as
`models/nlp_vectorizer.joblib` and `models/nlp_urgency_model.joblib`.
`src/nlp.py` loads these artifacts in `analyze_note(text)` and extracts the
first machine ID matching `M-\d+` plus the earliest matching issue keyword
category.

### NLP data checks and limitation

There are 17 duplicate rows (14 repeated note texts). **Conflicting-label note
text groups: 0** (0 rows affected). The train/test and cross-validation splits
keep each exact note text in one group only. The maintenance notes may be
synthetic or templated; these near-perfect scores on a small dataset do not
establish real-world performance.

## Stage 6 - Sensor explainability

Run the saved Random Forest inference and create its SHAP artifacts:

```powershell
python src/xai.py
```

`src/xai.py` loads `models/sensor_random_forest.joblib` and the train-fitted
`models/sensor_scaler.joblib`; it does not train a model or import TensorFlow.
`predict_failure(input_dict)` takes the five raw sensor values and `Type`, then
creates `temp_diff`, `power`, one-hot type columns, and tool-wear bands before
scaling only the continuous inputs. It returns a failure probability and the
three strongest feature names for the prediction. The generated plots are
`outputs/shap_global.png` (global class-1 SHAP bar plot) and
`outputs/shap_single.png` (single-reading SHAP waterfall); the signed local
contributions also drive the plain-English sentence in
`outputs/shap_summary.txt`. Global SHAP uses a reproducible sample of up to
500 rows from the saved training split.

If TreeExplainer or SHAP plotting fails, the script warns with the exception
and uses the Random Forest `feature_importances_` to save clearly labeled
fallback plots and summary. Those importances are global, not a local
explanation of the sample. This fallback does not affect the model's predicted
failure probability.

## Stage 5 - Multi-agent orchestration

`src/agents.py` exposes `VisionAgent`, `PredictiveAgent`, `KnowledgeAgent`,
`DecisionAgent`, and `run_pipeline(inputs)`. The input dictionary contains
`image_path`, `sensor_dict`, `issue`, and `urgency` (`Low`, `Medium`, or
`High`). The pipeline runs image inference, the saved sensor predictor, SOP
retrieval, and then the decision rules, printing each agent's JSON result.
TensorFlow is imported only when the vision model is first loaded. If loading
fails, the vision result explicitly reports `vision model unavailable`.

The decision is STOP when failure probability is at least 0.5 or the vision
label is `def`; otherwise High urgency gives INSPECT and other urgency levels
give CONTINUE. Risk score is the maximum of failure probability, defective
image confidence when applicable, and urgency risk (Low=0.2, Medium=0.5,
High=0.8). The returned decision is a recommendation only; a supervisor makes
the final decision.

Run the focused agent checks with `python tests/test_agents.py`.

## Stage 4 - SOP RAG

Run the page-aware SOP retrieval demo:

```powershell
python src/rag.py
```

By default, the SOP path is `data/Machine_SOP.pdf`. Set `SOP_PDF_PATH` in the
project-root `.env` file to configure another PDF path; relative paths resolve
from the project root. The loader extracts text page by page and splits it into
approximately 500-character chunks with a small overlap, retaining each
chunk's source filename and 1-based page number. It embeds chunks with
`all-MiniLM-L6-v2`; FAISS inner-product search is used when installed, otherwise
the normalized embeddings are searched with NumPy cosine similarity.
`src/rag.py` sets Transformers' supported `USE_TF=0` before loading the
SentenceTransformer model, so this RAG path uses PyTorch and does not attempt to
load the TensorFlow runtime blocked by this laptop's Windows policy.

`search(question)` returns the three most similar chunks. Without an API key,
`answer_with_rag(question)` returns a template followed by the retrieved SOP
passages. If `GEMINI_API_KEY` or `GROQ_API_KEY` is set in `.env`, the answer is
generated with the matching provider and the instruction `Answer ONLY from the
given context.` The RAG call supplies only retrieved SOP chunks as context.
`GEMINI_MODEL` selects the Gemini model and defaults to `gemini-2.5-flash`.
`compare_with_without_rag(question)` displays the grounded response beside an
ungrounded comparison; without an API key, that comparison explicitly reports
that it has no SOP context rather than inventing instructions. LLM request
errors return the same retrieval fallback instead of crashing; only HTTP status
codes are printed. On a Gemini 404, the client lists model names that support
`generateContent`, without displaying the API key or request URL.

## Stage 7-8 - Human decision and Flask web app

Run `python server.py`, then open http://127.0.0.1:5000. The web app uses Flask.
`app.py` is the earlier Streamlit version and is kept for reference.

The app shows an AI recommendation: STOP, INSPECT, or CONTINUE. It never
executes the recommendation. A supervisor chooses APPROVE, REJECT, or MODIFY;
each choice appends a row to `decisions.csv` with the timestamp, inputs, AI
recommendation, human decision, and reason.

For Render, use build command `pip install -r requirements.txt` and start
command `python server.py`. Set `GEMINI_API_KEY` and `GEMINI_MODEL` to
`gemini-flash-latest` in the service environment. The free plan may sleep, and
the first load can be slow.

Limitations: AI4I data is synthetic, and casting images come from a different
factory than the sensor data. The vision model was tested on Kaggle, not this
laptop, because Windows Application Control blocks its TensorFlow runtime.
Maintenance notes may be templated. Recommendations are decision support only;
the supervisor makes the final decision.

Datasets, models, and APIs: AI4I 2020 (UCI), casting product images (Kaggle),
provided `maintenance_notes.csv` and `Machine_SOP.pdf`, MobileNetV2 pretrained
on ImageNet, scikit-learn Logistic Regression and Random Forest, Keras ANN
(Google Colab), TF-IDF, sentence-transformers `all-MiniLM-L6-v2`, Google Gemini
API, SHAP, and Grad-CAM.
![Architecture](docs/architecture.png)