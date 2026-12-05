"""Train and evaluate the Stage 3 maintenance-note urgency model."""

import inspect
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
LABEL_ORDER = ["Low", "Medium", "High"]
RANDOM_STATE = 42


def _make_classifier() -> LogisticRegression:
    """Create LogisticRegression with auto multiclass behavior when supported."""
    kwargs: Dict[str, object] = {
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
    }
    if "multi_class" in inspect.signature(LogisticRegression).parameters:
        kwargs["multi_class"] = "auto"
    # Recent scikit-learn releases removed multi_class; their default is multinomial.
    return LogisticRegression(**kwargs)


def train_and_evaluate(root: Path = ROOT) -> Dict[str, object]:
    """Run grouped holdout evaluation, grouped 5-fold CV, and save artifacts."""
    project_root = Path(root).resolve()
    data_path = project_root / "data" / "maintenance_notes.csv"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(data_path)
    if list(data.columns) != ["note", "urgency"]:
        raise ValueError(
            f"Expected columns ['note', 'urgency']; found {list(data.columns)}."
        )
    if data[["note", "urgency"]].isna().any().any():
        raise ValueError("Maintenance notes contain missing text or urgency labels.")
    if set(data["urgency"].unique()) != set(LABEL_ORDER):
        raise ValueError(
            f"Expected urgency labels {LABEL_ORDER}; "
            f"found {sorted(data['urgency'].unique())}."
        )

    notes = data["note"].astype(str)
    labels = data["urgency"].astype(str)
    label_counts_by_note = data.groupby("note")["urgency"].nunique()
    conflicting_notes = label_counts_by_note[label_counts_by_note > 1].index
    conflict_count = len(conflicting_notes)
    conflict_row_count = int(data["note"].isin(conflicting_notes).sum())

    holdout = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(
        holdout.split(notes, labels, groups=notes)
    )
    train_groups = set(notes.iloc[train_indices])
    test_groups = set(notes.iloc[test_indices])
    overlap_count = len(train_groups & test_groups)
    if overlap_count:
        raise AssertionError(
            f"Grouped holdout has {overlap_count} note texts in both splits."
        )

    x_train = notes.iloc[train_indices]
    x_test = notes.iloc[test_indices]
    y_train = labels.iloc[train_indices]
    y_test = labels.iloc[test_indices]

    cv_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("classifier", _make_classifier()),
        ]
    )
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    cv_scores = cross_val_score(
        cv_pipeline,
        notes,
        labels,
        cv=cv,
        scoring="f1_macro",
        groups=notes,
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)
    model = _make_classifier()
    model.fit(x_train_tfidf, y_train)
    predictions = model.predict(x_test_tfidf)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
    }
    matrix = confusion_matrix(y_test, predictions, labels=LABEL_ORDER)

    vectorizer_path = models_dir / "nlp_vectorizer.joblib"
    model_path = models_dir / "nlp_urgency_model.joblib"
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(model, model_path)

    print(f"Dataset rows: {len(data)}")
    print(
        "Urgency counts: "
        f"{data['urgency'].value_counts().reindex(LABEL_ORDER).to_dict()}"
    )
    print(
        f"Conflicting note text groups: {conflict_count}; "
        f"rows in those groups: {conflict_row_count}"
    )
    print(
        f"Grouped split rows: train={len(x_train)}, test={len(x_test)}; "
        f"unique note groups: train={len(train_groups)}, test={len(test_groups)}, "
        f"overlap={overlap_count} "
        f"(GroupShuffleSplit, test_size=0.2, random_state={RANDOM_STATE})"
    )
    print(
        "Grouped test urgency counts: "
        f"{y_test.value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()}"
    )
    print("\nTEST METRICS:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print(f"confusion_matrix (labels={LABEL_ORDER}):\n{matrix}")
    print(
        "5-fold duplicate-grouped macro F1 scores: "
        + ", ".join(f"{score:.4f}" for score in cv_scores)
    )
    print(f"5-fold grouped cross-validation mean F1: {cv_scores.mean():.4f}")
    print("Saved files:")
    print(f"  {vectorizer_path.relative_to(project_root)}")
    print(f"  {model_path.relative_to(project_root)}")

    return {
        "metrics": metrics,
        "confusion_matrix": matrix,
        "cv_f1_scores": cv_scores,
        "cv_mean_f1": float(cv_scores.mean()),
        "conflicting_note_groups": conflict_count,
        "conflicting_note_rows": conflict_row_count,
        "vectorizer_path": str(vectorizer_path),
        "model_path": str(model_path),
    }


if __name__ == "__main__":
    train_and_evaluate()
