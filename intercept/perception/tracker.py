"""Линейный фильтр Калмана CV/CA; измерения сливаются в момент съёмки.

Внутреннее состояние остаётся на времени последнего измерения. Выдача оценки
экстраполирует копию к текущему времени: постоянная задержка не превращается
в систематическое отставание трека. Истинная скорость X фильтру недоступна.
"""

from __future__ import annotations

import math

import numpy as np

from ..config import ObservationConfig
from ..swarm.types import TargetEstimate
from .observation import Measurement


class KalmanTracker:
    def __init__(self, cfg: ObservationConfig):
        self.cfg = cfg
        self.order = 2 if cfg.tracker == "cv" else 3

    def reset(self, pos: np.ndarray, t: float = 0.0) -> None:
        c, n = self.cfg, self.order
        self.x = np.zeros(3 * n)
        self.x[:3] = pos
        self.P = np.diag([c.initial_position_std**2] * 3 + [c.initial_velocity_std**2] * (3 * (n - 1)))
        self.t = t
        self.last_seen: float | None = None

    def _predict(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        dt = t - self.t
        if dt < -1e-9:
            raise ValueError("tracker: время не может идти назад")
        dt = max(dt, 0.0)
        n = self.order
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                A[i, j] = dt ** (j - i) / math.factorial(j - i)
        F = np.kron(A, np.eye(3))
        # Белый шум высшей производной, точная дискретизация интеграторов.
        Q = np.empty((n, n))
        for i in range(n):
            for j in range(n):
                power = 2 * n - 1 - i - j
                Q[i, j] = dt**power / (power * math.factorial(n - 1 - i) * math.factorial(n - 1 - j))
        return F @ self.x, F @ self.P @ F.T + np.kron(Q, np.eye(3)) * self.cfg.process_std**2

    def update(self, measurements: list[Measurement], t: float) -> TargetEstimate:
        fresh = False
        for m in sorted(measurements, key=lambda x: (x.t, x.observer)):
            if m.t > t + 1e-9:
                raise ValueError("tracker: измерение из будущего")
            if m.t < self.t - 1e-9:
                continue  # просроченное измерение при сменном датчике
            self.x, self.P = self._predict(m.t)
            self.t = m.t
            R = m.covariance + np.eye(3) * 1e-12
            K = np.linalg.solve(self.P[:3, :3] + R, self.P[:3, :]).T
            self.x += K @ (m.pos - self.x[:3])
            H = np.zeros((3, len(self.x)))
            H[:, :3] = np.eye(3)
            A = np.eye(len(self.x)) - K @ H
            self.P = A @ self.P @ A.T + K @ R @ K.T  # форма Джозефа
            self.last_seen = m.t
            fresh = True
        x, _ = self._predict(t)
        return TargetEstimate(x[:3].copy(), x[3:6].copy(), t, fresh)

    def covariance(self, t: float) -> np.ndarray:
        return self._predict(t)[1]
