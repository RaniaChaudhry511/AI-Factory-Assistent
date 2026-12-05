"""Focused tests for agent decision rules and pipeline orchestration."""

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import agents


class AgentDecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.knowledge = {"steps": "SOP excerpt", "source": "Machine_SOP.pdf", "page": 2}

    def test_decision_thresholds_and_risk_score(self) -> None:
        decision = agents.DecisionAgent(
            {"label": "ok", "confidence": 0.9},
            {"failure_prob": 0.5, "top_risk_factors": []},
            self.knowledge,
            "Low",
        )
        self.assertEqual(decision["action"], "STOP")
        self.assertEqual(decision["risk_score"], 0.5)

        decision = agents.DecisionAgent(
            {"label": "def", "confidence": 0.85},
            {"failure_prob": 0.1, "top_risk_factors": []},
            self.knowledge,
            "Medium",
        )
        self.assertEqual(decision["action"], "STOP")
        self.assertEqual(decision["risk_score"], 0.85)

        decision = agents.DecisionAgent(
            {"label": None, "confidence": None},
            {"failure_prob": 0.1, "top_risk_factors": []},
            self.knowledge,
            "High",
        )
        self.assertEqual(decision["action"], "INSPECT")
        self.assertEqual(decision["risk_score"], 0.8)

        decision = agents.DecisionAgent(
            {"label": "ok", "confidence": 0.8},
            {"failure_prob": 0.1, "top_risk_factors": []},
            self.knowledge,
            "Medium",
        )
        self.assertEqual(decision["action"], "CONTINUE")
        self.assertEqual(decision["risk_score"], 0.5)

    def test_vision_load_failure_returns_requested_fallback(self) -> None:
        with patch.object(agents, "_load_vision_artifacts", return_value=(None, None, None)):
            self.assertEqual(
                agents.VisionAgent("image.jpg"),
                {
                    "label": None,
                    "confidence": None,
                    "error": "vision model unavailable",
                },
            )

    def test_pipeline_runs_agents_in_order_and_returns_decision(self) -> None:
        calls = []

        def fake_vision(image_path):
            calls.append("vision")
            return {"label": "ok", "confidence": 0.7}

        def fake_predictive(sensor_dict):
            calls.append("predictive")
            return {"failure_prob": 0.1, "top_risk_factors": ["Torque [Nm]"]}

        def fake_knowledge(issue, urgency):
            calls.append("knowledge")
            return self.knowledge

        inputs = {
            "image_path": "sample.jpg",
            "sensor_dict": {"sensor": 1},
            "issue": "overheating",
            "urgency": "High",
        }
        output = io.StringIO()
        with (
            patch.object(agents, "VisionAgent", side_effect=fake_vision),
            patch.object(agents, "PredictiveAgent", side_effect=fake_predictive),
            patch.object(agents, "KnowledgeAgent", side_effect=fake_knowledge),
            contextlib.redirect_stdout(output),
        ):
            decision = agents.run_pipeline(inputs)

        self.assertEqual(calls, ["vision", "predictive", "knowledge"])
        self.assertEqual(decision["action"], "INSPECT")
        for name in ("VisionAgent", "PredictiveAgent", "KnowledgeAgent", "DecisionAgent"):
            self.assertIn(f"{name}:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
