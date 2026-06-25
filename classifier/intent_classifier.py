import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib


@dataclass(frozen=True)
class IntentPrediction:
    label: str
    confidence: float
    source: str = "sklearn"

    @property
    def percentage(self) -> str:
        return f"{self.confidence * 100:.1f}%"


class SklearnIntentClassifier:
    def __init__(
        self,
        model_path: str | Path | None = None,
        min_confidence: float | None = None,
        allowed_labels: Iterable[str] | None = None,
    ) -> None:
        self.model_path = Path(
            model_path
            or os.getenv("INTENT_CLASSIFIER_MODEL_PATH", "models/intent_classifier.joblib")
        )
        self.min_confidence = (
            min_confidence
            if min_confidence is not None
            else float(os.getenv("INTENT_CLASSIFIER_MIN_CONFIDENCE", "0.50"))
        )
        self.allowed_labels = set(allowed_labels or [])
        self.model = self._load_model()

    @property
    def is_available(self) -> bool:
        return self.model is not None

    def predict(self, query: str) -> IntentPrediction | None:
        if not self.model or not query.strip():
            return None

        predicted_label = str(self.model.predict([query])[0])

        if self.allowed_labels and predicted_label not in self.allowed_labels:
            return None

        confidence = self._predict_confidence(query, predicted_label)
        return IntentPrediction(label=predicted_label, confidence=confidence)

    def predict_confident(self, query: str) -> IntentPrediction | None:
        prediction = self.predict(query)

        if prediction and prediction.confidence >= self.min_confidence:
            return prediction

        return None

    def _load_model(self):
        if not self.model_path.exists():
            return None

        return joblib.load(self.model_path)

    def _predict_confidence(self, query: str, predicted_label: str) -> float:
        if not hasattr(self.model, "predict_proba"):
            return 1.0

        probabilities = self.model.predict_proba([query])[0]
        classes = [str(label) for label in self.model.classes_]
        class_index = classes.index(predicted_label)
        return float(probabilities[class_index])
