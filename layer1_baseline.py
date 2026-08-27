"""
layer1_baseline.py

Layer 1 of the FDIR architecture: Z-score + EWMA statistical baseline check.
Runs continuously, across all flight phases, on every sensor simultaneously.

This is the bug-fixed version (dead ewma_threshold param removed, zero-
variance lockout fixed via min_std floor, warm-up contamination fixed via
early outlier rejection) — see baseline_fdir.py history for the bug trail.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from enum import Enum
import math


class Status(str, Enum):
    NORMAL = "NORMAL"
    ANOMALY_ZSCORE = "ANOMALY_ZSCORE"
    ANOMALY_EWMA = "ANOMALY_EWMA"
    ANOMALY_BOTH = "ANOMALY_BOTH"
    WARMING_UP = "WARMING_UP"
    WARMUP_REJECTED = "WARMUP_REJECTED"

    @property
    def is_anomaly(self) -> bool:
        return self in (Status.ANOMALY_ZSCORE, Status.ANOMALY_EWMA, Status.ANOMALY_BOTH)


@dataclass
class BaselineResult:
    sensor_id: str
    timestep: int
    value: float
    z_score: float
    ewma_value: float
    ewma_z_score: float
    status: Status

    def __repr__(self) -> str:
        return (
            f"[t={self.timestep:>5}] {self.sensor_id}: value={self.value:.3f} "
            f"z={self.z_score:+.2f} ewma={self.ewma_value:.3f} "
            f"ewma_z={self.ewma_z_score:+.2f} -> {self.status.value}"
        )


class SensorBaseline:
    """Streaming Z-score + EWMA anomaly detector for a single sensor channel."""

    def __init__(
        self,
        sensor_id: str,
        window_size: int = 50,
        min_samples: int = 20,
        bootstrap_min: int = 5,
        z_threshold: float = 3.0,
        ewma_alpha: float = 0.2,
        ewma_threshold: float = 3.0,
        min_std: float = 1e-6,
        warmup_threshold_multiplier: float = 2.0,
    ):
        self.sensor_id = sensor_id
        self.window_size = window_size
        self.min_samples = min_samples
        self.bootstrap_min = bootstrap_min
        self.z_threshold = z_threshold
        self.ewma_alpha = ewma_alpha
        self.ewma_threshold = ewma_threshold
        self.min_std = min_std
        self.warmup_threshold_multiplier = warmup_threshold_multiplier

        self._window: deque[float] = deque()
        self._sum = 0.0
        self._sumsq = 0.0
        self._ewma_value: float | None = None
        self._t = 0

    def _push(self, value: float) -> None:
        self._window.append(value)
        self._sum += value
        self._sumsq += value * value
        if len(self._window) > self.window_size:
            old = self._window.popleft()
            self._sum -= old
            self._sumsq -= old * old

    def _mean_std(self) -> tuple[float, float]:
        n = len(self._window)
        if n == 0:
            return 0.0, 0.0
        mean = self._sum / n
        if n < 2:
            return mean, 0.0
        var = max((self._sumsq - n * mean * mean) / (n - 1), 0.0)
        return mean, math.sqrt(var)

    def _effective_std(self, std: float) -> float:
        return max(std, self.min_std)

    def _ewma_control_limit(self, std_eff: float, n: int) -> float:
        a = self.ewma_alpha
        factor = (a / (2 - a)) * (1 - (1 - a) ** (2 * n))
        sigma_ewma = std_eff * math.sqrt(max(factor, 0.0))
        return self.ewma_threshold * sigma_ewma

    def update(self, value: float) -> BaselineResult:
        self._t += 1

        if self._ewma_value is None:
            self._ewma_value = value
        else:
            self._ewma_value = (
                self.ewma_alpha * value + (1 - self.ewma_alpha) * self._ewma_value
            )

        n_have = len(self._window)

        if n_have < self.bootstrap_min:
            self._push(value)
            return BaselineResult(
                sensor_id=self.sensor_id, timestep=self._t, value=value,
                z_score=0.0, ewma_value=self._ewma_value, ewma_z_score=0.0,
                status=Status.WARMING_UP,
            )

        mean, std = self._mean_std()
        std_eff = self._effective_std(std)
        in_warmup = n_have < self.min_samples
        threshold_mult = self.warmup_threshold_multiplier if in_warmup else 1.0

        z = (value - mean) / std_eff
        z_flag = abs(z) > self.z_threshold * threshold_mult

        limit = self._ewma_control_limit(std_eff, self._t) * threshold_mult
        ewma_dev = self._ewma_value - mean
        ewma_z = ewma_dev / (limit / self.ewma_threshold / threshold_mult)
        ewma_flag = abs(ewma_dev) > limit

        if in_warmup:
            status = Status.WARMUP_REJECTED if (z_flag or ewma_flag) else Status.WARMING_UP
        elif z_flag and ewma_flag:
            status = Status.ANOMALY_BOTH
        elif z_flag:
            status = Status.ANOMALY_ZSCORE
        elif ewma_flag:
            status = Status.ANOMALY_EWMA
        else:
            status = Status.NORMAL

        if status in (Status.NORMAL, Status.WARMING_UP):
            self._push(value)

        return BaselineResult(
            sensor_id=self.sensor_id, timestep=self._t, value=value,
            z_score=z, ewma_value=self._ewma_value, ewma_z_score=ewma_z,
            status=status,
        )


class MultiSensorBaseline:
    """Runs Layer 1 across several sensor channels in a single call per timestep."""

    def __init__(self, sensor_configs: dict[str, dict]):
        self.detectors = {
            sid: SensorBaseline(sensor_id=sid, **cfg)
            for sid, cfg in sensor_configs.items()
        }

    def update(self, readings: dict[str, float]) -> dict[str, BaselineResult]:
        """
        readings: {sensor_id: value} for ALL sensors at this timestep.
        Every sensor is processed in this single call — this is the
        "parallel across sensors" property: nothing about sensor B's
        detector depends on having finished processing sensor A first.
        """
        return {
            sid: self.detectors[sid].update(val)
            for sid, val in readings.items()
            if sid in self.detectors
        }

    def any_anomaly(self, results: dict[str, BaselineResult]) -> bool:
        return any(r.status.is_anomaly for r in results.values())

    def anomalous_sensors(self, results: dict[str, BaselineResult]) -> list[str]:
        return [sid for sid, r in results.items() if r.status.is_anomaly]
