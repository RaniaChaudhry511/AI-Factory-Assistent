"""Connect the vision, sensor, and SOP agents for a human-reviewed recommendation."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .xai import predict_failure
else:
    from xai import predict_failure


ROOT = Path(__file__).resolve().parents[1]
VISION_MODEL_PATH = ROOT / "models" / "cnn_defect.keras"
TRAIN_IMAGE_DIR = ROOT / "data" / "images" / "train"

FAILURE_STOP_THRESHOLD = 0.5
URGENCY_RISK = {"Low": 0.2, "Medium": 0.5, "High": 0.8}

_VISION_LOAD_ATTEMPTED = False
_VISION_MODEL: Any = None
_VISION_CLASS_NAMES: Optional[List[str]] = None
_VISION_TF: Any = None


def _load_vision_artifacts() -> Tuple[Any, Optional[List[str]], Any]:
    """Import TensorFlow and load the saved image model only when first needed."""
    global _VISION_LOAD_ATTEMPTED, _VISION_MODEL, _VISION_CLASS_NAMES, _VISION_TF
    if _VISION_LOAD_ATTEMPTED:
        return _VISION_MODEL, _VISION_CLASS_NAMES, _VISION_TF

    _VISION_LOAD_ATTEMPTED = True
    try:
        import tensorflow as tf

        class_names = sorted(
            path.name for path in TRAIN_IMAGE_DIR.iterdir() if path.is_dir()
        )
        if len(class_names) != 2:
            raise ValueError("Expected two training image class folders.")

        _VISION_MODEL = tf.keras.models.load_model(VISION_MODEL_PATH)
        _VISION_CLASS_NAMES = class_names
        _VISION_TF = tf
    except Exception:
        _VISION_MODEL = None
        _VISION_CLASS_NAMES = None
        _VISION_TF = None

    return _VISION_MODEL, _VISION_CLASS_NAMES, _VISION_TF


def _public_image_label(class_name: str) -> str:
    normalized = class_name.casefold()
    if "def" in normalized:
        return "def"
    if "ok" in normalized:
        return "ok"
    raise ValueError(f"Unsupported image class folder: {class_name}")


def VisionAgent(image_path: str) -> Dict[str, object]:
    """Predict the image class and its confidence using the saved CNN."""
    model, class_names, tf = _load_vision_artifacts()
    if model is None or class_names is None or tf is None:
        return {
            "label": None,
            "confidence": None,
            "error": "vision model unavailable",
        }

    try:
        import numpy as np

        image = tf.keras.utils.load_img(image_path, target_size=(224, 224))
        image_array = tf.keras.utils.img_to_array(image)
        batch = np.expand_dims(image_array, axis=0)
        prediction = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
        if prediction.size != 1 or not np.isfinite(prediction[0]):
            raise ValueError("CNN must return one finite sigmoid score.")

        positive_probability = float(prediction[0])
        if not 0.0 <= positive_probability <= 1.0:
            raise ValueError("CNN sigmoid score must be in [0, 1].")
        class_index = int(positive_probability >= 0.5)
        return {
            "label": _public_image_label(class_names[class_index]),
            "confidence": (
                positive_probability
                if class_index == 1
                else 1.0 - positive_probability
            ),
        }
    except Exception:
        return {
            "label": None,
            "confidence": None,
            "error": "vision inference failed",
        }


def PredictiveAgent(sensor_dict: Dict[str, object]) -> Dict[str, object]:
    """Return the saved sensor model's probability and risk factors."""
    return predict_failure(sensor_dict)


def KnowledgeAgent(issue: str, urgency: str) -> Dict[str, object]:
    """Return the top SOP passage relevant to the maintenance issue and urgency."""
    if not isinstance(issue, str) or not issue.strip():
        raise ValueError("Issue must be a non-empty string.")
    if not isinstance(urgency, str) or urgency.strip().title() not in URGENCY_RISK:
        raise ValueError("Urgency must be Low, Medium, or High.")

    try:
        if __package__:
            from .rag import search
        else:
            from rag import search
    except ImportError:
        return {
            "source": None,
            "page": None,
            "steps": None,
            "error": "knowledge unavailable",
        }

    matches = search(f"{issue.strip()} {urgency.strip()}")
    if isinstance(matches, dict):
        return {
            "source": None,
            "page": None,
            "steps": None,
            "error": matches.get("answer", "knowledge unavailable"),
        }
    if not matches:
        return {"steps": "", "source": None, "page": None}

    best_match = matches[0]
    return {
        "steps": best_match["text"],
        "source": best_match["source"],
        "page": best_match["page"],
    }


def DecisionAgent(
    vision: Dict[str, object],
    predictive: Dict[str, object],
    knowledge: Dict[str, object],
    urgency: str,
) -> Dict[str, object]:
    """Combine the agent signals using the project's fixed human-review rules."""
    normalized_urgency = urgency.strip().title()
    if normalized_urgency not in URGENCY_RISK:
        raise ValueError("Urgency must be Low, Medium, or High.")

    failure_probability = float(predictive["failure_prob"])
    if not 0.0 <= failure_probability <= 1.0:
        raise ValueError("failure_prob must be in [0, 1].")

    vision_label = str(vision.get("label") or "").strip().casefold()
    is_defective = vision_label in {"def", "defective"} or vision_label.startswith(
        ("def_", "def-")
    )
    confidence_value = vision.get("confidence")
    risk_values = [failure_probability, URGENCY_RISK[normalized_urgency]]
    if is_defective and confidence_value is not None:
        vision_confidence = float(confidence_value)
        if not 0.0 <= vision_confidence <= 1.0:
            raise ValueError("vision confidence must be in [0, 1].")
        risk_values.append(vision_confidence)

    risk_score = max(risk_values)
    if failure_probability >= FAILURE_STOP_THRESHOLD or is_defective:
        action = "STOP"
    elif normalized_urgency == "High":
        action = "INSPECT"
    else:
        action = "CONTINUE"

    reasons = []
    if failure_probability >= FAILURE_STOP_THRESHOLD:
        reasons.append(
            f"Failure probability {failure_probability:.3f} meets the "
            f"{FAILURE_STOP_THRESHOLD:.1f} STOP threshold."
        )
    if is_defective:
        reasons.append("VisionAgent classified the product as defective.")
    if normalized_urgency == "High":
        reasons.append("High urgency contributes 0.8 to the risk score.")
    if vision.get("error"):
        reasons.append(f"Vision result unavailable: {vision['error']}.")
    if knowledge.get("source") and knowledge.get("page") is not None:
        reasons.append(
            f"SOP passage retrieved from {knowledge['source']}, page {knowledge['page']}."
        )
    if not reasons:
        reasons.append(
            f"No STOP trigger was met; urgency is {normalized_urgency}."
        )

    return {
        "risk_score": float(risk_score),
        "action": action,
        "reasons": reasons,
    }


def _print_agent_result(name: str, result: Dict[str, object]) -> None:
    print(f"{name}:")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def run_pipeline(inputs: Dict[str, object]) -> Dict[str, object]:
    """Run Vision, Predictive, Knowledge, then Decision and return the recommendation.

    Expected keys: ``image_path``, ``sensor_dict``, ``issue``, and ``urgency``.
    """
    image_path = inputs["image_path"]
    sensor_dict = inputs["sensor_dict"]
    issue = inputs["issue"]
    urgency = inputs["urgency"]
    if not isinstance(image_path, (str, Path)):
        raise TypeError("image_path must be a string or Path.")
    if not isinstance(sensor_dict, dict):
        raise TypeError("sensor_dict must be a dictionary.")
    if not isinstance(issue, str):
        raise TypeError("issue must be a string.")
    if not isinstance(urgency, str):
        raise TypeError("urgency must be a string.")

    vision = VisionAgent(str(image_path))
    _print_agent_result("VisionAgent", vision)

    predictive = PredictiveAgent(sensor_dict)
    _print_agent_result("PredictiveAgent", predictive)

    knowledge = KnowledgeAgent(issue, urgency)
    _print_agent_result("KnowledgeAgent", knowledge)

    decision = DecisionAgent(vision, predictive, knowledge, urgency)
    _print_agent_result("DecisionAgent", decision)
    return decision
