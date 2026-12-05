"""Inference helpers for maintenance-note urgency and entity extraction."""

import re
from pathlib import Path
from typing import Dict, Optional

import joblib


MACHINE_ID_PATTERN = r"M-\d+"
ISSUE_KEYWORDS = {
    "overheating": ("overheat", "hot", "heat"),
    "vibration": ("vibration", "vibrate", "shaking"),
    "leak": ("leak", "leaking", "drip"),
    "wear": ("worn", "wear", "worn out"),
    "noise": ("noise", "noisy", "loud"),
    "electrical": ("electrical", "short circuit", "sparks"),
}
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def _extract_issue(text: str) -> Optional[str]:
    """Return the issue whose keyword appears earliest in the note."""
    matches = []
    for issue_order, (issue, keywords) in enumerate(ISSUE_KEYWORDS.items()):
        for keyword in keywords:
            match = re.search(re.escape(keyword), text, flags=re.IGNORECASE)
            if match:
                matches.append((match.start(), issue_order, issue))
    if not matches:
        return None
    return min(matches)[2]


def analyze_note(text: str) -> Dict[str, Optional[str]]:
    """Predict urgency from saved artifacts and extract machine ID and issue."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    vectorizer_path = MODEL_DIR / "nlp_vectorizer.joblib"
    model_path = MODEL_DIR / "nlp_urgency_model.joblib"
    if not vectorizer_path.is_file():
        raise FileNotFoundError(f"Saved TF-IDF vectorizer not found: {vectorizer_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved urgency model not found: {model_path}")

    vectorizer = joblib.load(vectorizer_path)
    model = joblib.load(model_path)
    urgency = str(model.predict(vectorizer.transform([text]))[0])
    machine_match = re.search(MACHINE_ID_PATTERN, text)
    return {
        "urgency": urgency,
        "machine_id": machine_match.group(0) if machine_match else None,
        "issue": _extract_issue(text),
    }
