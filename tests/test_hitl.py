"""Focused tests for saving validated human decisions."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import hitl


class HumanDecisionTests(unittest.TestCase):
    def test_valid_decision_creates_header_and_row(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            decisions_path = Path(temporary_directory) / "decisions.csv"
            inputs = {"machine_id": "M-14", "sensor": {"temperature": 300}}

            with patch.object(hitl, "DECISIONS_PATH", decisions_path):
                hitl.save_decision(
                    inputs,
                    {"action": "INSPECT", "risk_score": 0.8},
                    "APPROVE",
                    "Supervisor confirmed the inspection.",
                )

            with decisions_path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = list(reader)

            self.assertEqual(reader.fieldnames, hitl.CSV_COLUMNS)
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["timestamp"])
            self.assertEqual(json.loads(rows[0]["inputs"]), inputs)
            self.assertEqual(
                json.loads(rows[0]["ai_recommendation"]),
                {"action": "INSPECT", "risk_score": 0.8},
            )
            self.assertEqual(rows[0]["human_decision"], "APPROVE")
            self.assertEqual(rows[0]["reason"], "Supervisor confirmed the inspection.")

    def test_invalid_decision_raises_value_error_without_creating_log(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            decisions_path = Path(temporary_directory) / "decisions.csv"

            with patch.object(hitl, "DECISIONS_PATH", decisions_path):
                with self.assertRaises(ValueError):
                    hitl.save_decision({}, "CONTINUE", "approve", "Not an allowed value.")

            self.assertFalse(decisions_path.exists())


if __name__ == "__main__":
    unittest.main()
