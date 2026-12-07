"""Типы роя: оценка цели, прогноз, роль, наблюдение роя."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.types import AgentState, Vec3


@dataclass
class TargetEstimate:
    """Оценка состояния X после наблюдения/фильтрации; visible — есть доставленные измерения."""

    pos: Vec3
    vel: Vec3
    t: float
    visible: bool = True


@dataclass
class Prediction:
    """Многовариантный прогноз X: M гипотез-траекторий с весами.

    trajectories[m, j] — положение X через j·dt секунд, valid[m] — число осмысленных точек
    (дальше траектория дописана последним значением).
    """

    trajectories: np.ndarray  # (M, T, 3)
    weights: np.ndarray  # (M,), сумма 1
    dt: float
    valid: np.ndarray  # (M,) int
    goal_probs: np.ndarray | None = None  # (K,) вероятности целей или None
    hyp_goal: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # (M,) индекс цели или -1

    @property
    def n_hyp(self) -> int:
        return len(self.weights)

    @property
    def main(self) -> int:
        return int(np.argmax(self.weights))

    def position_at(self, m: int, tau: float) -> Vec3:
        """Положение по гипотезе m через tau секунд (линейная интерполяция)."""
        T = int(self.valid[m])
        x = float(np.clip(tau / self.dt, 0, T - 1))
        j = int(x)
        if j >= T - 1:
            return self.trajectories[m, T - 1].copy()
        f = x - j
        return self.trajectories[m, j] * (1 - f) + self.trajectories[m, j + 1] * f


@dataclass(frozen=True)
class Role:
    kind: str  # "tracker" | "blocker"
    hypothesis: int | None = None  # индекс гипотезы, которую закрывает блокер / ведёт трекер


@dataclass
class SwarmObs:
    t: float
    drones: list[AgentState]
    estimate: TargetEstimate

    def alive_idx(self) -> list[int]:
        return [i for i, d in enumerate(self.drones) if d.alive]
