"""
layer3_classifier.py

Layer 3 of the FDIR architecture: Random Forest fault classification.
Only runs AFTER Layer 1 or Layer 2 has already flagged an anomaly — it
answers "what kind of fault is this?", not "is there a fault?".

Trained on synthetic labeled fault examples (see synthetic_data.py). Each
training example is a feature vector taken at the moment of an anomaly
flag: per-sensor Z-scores (from Layer 1) plus reconstruction error (from
Layer 2B) plus DTW distance (from Layer 2A, 0 if not in startup phase).
Label is the fault type that generated that synthetic example.

*** The fault signatures used to generate training data are placeholders
(see synthetic_data.py header) — replace with real/simulated fault
patterns once your team's flight-sim data exists. The classifier
architecture itself doesn't need to change, only the training data. ***
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import RandomForestClassifier


@dataclass
class ClassificationResult:
    predicted_fault: str
    confidence: float
    all_probabilities: dict[str, float]

    def __repr__(self) -> str:
        return f"[Layer3] fault={self.predicted_fault} confidence={self.confidence:.1%}"


class FaultClassifier:
    def __init__(self, feature_names: list[str], random_state: int = 0):
        self.feature_names = feature_names
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=random_state,
            class_weight="balanced",
        )
        self._fitted = False

    def fit(self, X: list[list[float]], y: list[str]) -> None:
        X_arr = np.array(X, dtype=float)
        self.model.fit(X_arr, y)
        self._fitted = True

    def predict(self, feature_vector: dict[str, float]) -> ClassificationResult:
        if not self._fitted:
            raise RuntimeError("FaultClassifier.fit() must be called before predict()")

        x = np.array([[feature_vector.get(name, 0.0) for name in self.feature_names]])
        proba = self.model.predict_proba(x)[0]
        classes = self.model.classes_

        probs = dict(zip(classes, proba.tolist()))
        best_idx = int(np.argmax(proba))

        return ClassificationResult(
            predicted_fault=classes[best_idx],
            confidence=float(proba[best_idx]),
            all_probabilities=probs,
        )

    def holdout_accuracy(self, X_test: list[list[float]], y_test: list[str]) -> float:
        X_arr = np.array(X_test, dtype=float)
        return float(self.model.score(X_arr, y_test))
