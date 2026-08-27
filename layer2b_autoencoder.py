"""
layer2b_autoencoder.py

Layer 2B of the FDIR architecture: Autoencoder steady-state detection.
Trained ONLY on normal steady-state multi-sensor data. Reconstructs the
input; a rising reconstruction error signals the engine drifting away from
learned-normal behavior (slow parameter drift that no single sensor's
Layer 1 check may catch on its own).

Implementation note: this uses sklearn's MLPRegressor trained with the
input also as the target (a standard, well-tested way to build a small
autoencoder) rather than a hand-rolled backprop loop. Given the "no bugs"
requirement, reusing a tested library's gradient descent is a safer choice
than reimplementing it from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class AutoencoderResult:
    timestep: int
    reconstruction_error: float
    threshold: float
    is_anomaly: bool
    per_sensor_error: dict[str, float]

    def __repr__(self) -> str:
        verdict = "ANOMALY" if self.is_anomaly else "NORMAL"
        return (
            f"[AE t={self.timestep:>5}] recon_error={self.reconstruction_error:.4f} "
            f"threshold={self.threshold:.4f} -> {verdict}"
        )


class SteadyStateAutoencoder:
    """
    sensor_order: fixed list of sensor IDs defining the vector layout used
    for every call — training data and live data must use the same order.
    """

    def __init__(
        self,
        sensor_order: list[str],
        hidden_size: int = 6,
        k_threshold: float = 4.0,
        random_state: int = 0,
    ):
        self.sensor_order = sensor_order
        self.hidden_size = hidden_size
        self.k_threshold = k_threshold
        self.scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=(hidden_size,),
            activation="tanh",
            solver="adam",
            max_iter=2000,
            random_state=random_state,
            early_stopping=True,
            n_iter_no_change=20,
        )
        self._threshold: float | None = None
        self._t = 0

    def _vectorize(self, readings: dict[str, float]) -> np.ndarray:
        return np.array([readings[sid] for sid in self.sensor_order], dtype=float)

    def fit(self, normal_readings: list[dict[str, float]]) -> None:
        """
        normal_readings: list of {sensor_id: value} snapshots, ALL taken
        during confirmed-healthy steady-state operation. Nothing else
        should ever be used to train this model — that's the entire point
        of an autoencoder-based anomaly detector.
        """
        X = np.array([self._vectorize(r) for r in normal_readings])
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, X_scaled)

        # calibrate the anomaly threshold from the training set's own
        # reconstruction error distribution (mean + k*std), same
        # self-calibration philosophy as Layer 2A's DTW threshold.
        recon = self.model.predict(X_scaled)
        errors = np.mean((X_scaled - recon) ** 2, axis=1)
        self._threshold = float(np.mean(errors) + self.k_threshold * np.std(errors))

    def update(self, readings: dict[str, float]) -> AutoencoderResult:
        if self._threshold is None:
            raise RuntimeError("SteadyStateAutoencoder.fit() must be called before update()")

        self._t += 1
        x = self._vectorize(readings).reshape(1, -1)
        x_scaled = self.scaler.transform(x)
        recon = self.model.predict(x_scaled)

        per_sensor_sq_err = (x_scaled[0] - recon[0]) ** 2
        total_error = float(np.mean(per_sensor_sq_err))

        return AutoencoderResult(
            timestep=self._t,
            reconstruction_error=total_error,
            threshold=self._threshold,
            is_anomaly=total_error > self._threshold,
            per_sensor_error=dict(zip(self.sensor_order, per_sensor_sq_err.tolist())),
        )
