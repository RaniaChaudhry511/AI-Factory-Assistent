"""Persist human decisions that review AI recommendations."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DECISIONS_PATH = PROJECT_ROOT / "decisions.csv"
HUMAN_DECISIONS = {"APPROVE", "REJECT", "MODIFY"}
CSV_COLUMNS = [
    "timestamp",
    "inputs",
    "ai_recommendation",
    "human_decision",
    "reason",
]


def save_decision(
    inputs: Dict[str, Any],
    ai_recommendation: Any,
    human_decision: str,
    reason: str,
) -> None:
    """Append one human-reviewed recommendation to the project decision log."""
    if not isinstance(human_decision, str) or human_decision not in HUMAN_DECISIONS:
        raise ValueError("human_decision must be APPROVE, REJECT, or MODIFY.")

    inputs_json = json.dumps(inputs, ensure_ascii=False)
    if isinstance(ai_recommendation, (dict, list)):
        recommendation_value = json.dumps(ai_recommendation, ensure_ascii=False)
    else:
        recommendation_value = str(ai_recommendation)

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs_json,
        "ai_recommendation": recommendation_value,
        "human_decision": human_decision,
        "reason": reason,
    }

    write_header = not DECISIONS_PATH.exists() or DECISIONS_PATH.stat().st_size == 0
    with DECISIONS_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
