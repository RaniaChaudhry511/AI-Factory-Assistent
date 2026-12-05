"""Quick runnable smoke test for three maintenance-note examples."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp import analyze_note


SAMPLE_NOTES = [
    "M-14 overheat detected near the motor; temperature is unusually hot.",
    "M-03 oil leak and drip observed below the conveyor.",
    "M-21 vibration and shaking reported at the bearing.",
]
EXPECTED_ENTITIES = [
    ("M-14", "overheating"),
    ("M-03", "leak"),
    ("M-21", "vibration"),
]


def main() -> None:
    for note, (machine_id, issue) in zip(SAMPLE_NOTES, EXPECTED_ENTITIES):
        result = analyze_note(note)
        assert result["urgency"] in {"Low", "Medium", "High"}
        assert result["machine_id"] == machine_id
        assert result["issue"] == issue
        print(json.dumps({"note": note, **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
