"""
layer2a_dtw.py

Layer 2A of the FDIR architecture: Dynamic Time Warping (DTW) startup /
transient detection. Compares the live startup sequence against a library
of "golden run" nominal startups, warping the time axis to tolerate normal
timing variation, and flags an anomaly if the warped distance is
significantly larger than how much healthy golden runs differ from each
other.
"""

from __future__ import annotations

from dataclasses import dataclass
import statistics


def dtw_distance(a: list[float], b: list[float]) -> float:
    """
    Classic DTW distance (O(n*m) dynamic program) between two 1-D sequences.
    Cost per step is absolute difference. Returns the cumulative warped
    distance along the optimal alignment path, normalized by path length
    so sequences of different lengths are comparable.
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("dtw_distance: sequences must be non-empty")

    # cost[i][j] = cumulative distance aligning a[:i] with b[:j]
    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(a[i - 1] - b[j - 1])
            cost[i][j] = d + min(cost[i - 1][j], cost[i][j - 1], cost[i - 1][j - 1])

    # normalize by path length (roughly n+m) so distance is comparable
    # across sequences of different lengths, avoiding a bias toward
    # penalizing longer live sequences just for being longer.
    return cost[n][m] / (n + m)


@dataclass
class DTWResult:
    sensor_id: str
    distance: float
    threshold: float
    is_anomaly: bool

    def __repr__(self) -> str:
        verdict = "ANOMALY" if self.is_anomaly else "NORMAL"
        return (
            f"[DTW] {self.sensor_id}: distance={self.distance:.4f} "
            f"threshold={self.threshold:.4f} -> {verdict}"
        )


class StartupDTWDetector:
    """
    Holds a library of golden (healthy) startup sequences for one sensor.
    The anomaly threshold is self-calibrated from how much the golden runs
    naturally differ from each other (their own pairwise DTW distances),
    rather than an arbitrary hand-picked number — a live startup has to
    look MORE different from every golden run than healthy runs look from
    each other before it's flagged.
    """

    def __init__(self, sensor_id: str, golden_runs: list[list[float]], k_threshold: float = 3.0):
        if len(golden_runs) < 2:
            raise ValueError(
                "StartupDTWDetector needs at least 2 golden runs to "
                "self-calibrate a threshold from their pairwise distances."
            )
        self.sensor_id = sensor_id
        self.golden_runs = golden_runs
        self.k_threshold = k_threshold
        self.threshold = self._calibrate_threshold()

    def _calibrate_threshold(self) -> float:
        pairwise = []
        for i in range(len(self.golden_runs)):
            for j in range(i + 1, len(self.golden_runs)):
                pairwise.append(dtw_distance(self.golden_runs[i], self.golden_runs[j]))

        mean = statistics.mean(pairwise)
        std = statistics.pstdev(pairwise) if len(pairwise) > 1 else 0.0
        # if golden runs are near-identical (std~0), fall back to a small
        # margin above the mean so the threshold isn't exactly 0 — same
        # zero-tolerance lockout risk as Layer 1's min_std fix.
        margin = max(self.k_threshold * std, 0.05 * mean, 1e-6)
        return mean + margin

    def evaluate(self, live_sequence: list[float]) -> DTWResult:
        distances = [dtw_distance(live_sequence, g) for g in self.golden_runs]
        min_dist = min(distances)
        return DTWResult(
            sensor_id=self.sensor_id,
            distance=min_dist,
            threshold=self.threshold,
            is_anomaly=min_dist > self.threshold,
        )


class MultiSensorStartupDTW:
    """Runs Layer 2A across the startup-key sensors simultaneously."""

    def __init__(self, golden_runs_by_sensor: dict[str, list[list[float]]], k_threshold: float = 3.0):
        self.detectors = {
            sid: StartupDTWDetector(sid, runs, k_threshold=k_threshold)
            for sid, runs in golden_runs_by_sensor.items()
        }

    def evaluate(self, live_sequences: dict[str, list[float]]) -> dict[str, DTWResult]:
        return {
            sid: self.detectors[sid].evaluate(seq)
            for sid, seq in live_sequences.items()
            if sid in self.detectors
        }
