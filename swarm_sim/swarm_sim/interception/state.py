"""Неизменяемый снимок игры «нарушитель против перехватчиков».

GameState — полная и точная информация о всех участниках на момент t.
Именно его получают контроллеры: на первом этапе нет ни шума, ни задержек,
ни ограничений обзора.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..obstacle import Obstacle

INTRUDER = "intruder"
INTERCEPTOR = "interceptor"


class Outcome(str, Enum):
    """Состояние / исход игры."""

    RUNNING = "RUNNING"
    CAPTURE = "CAPTURE"
    BREAKTHROUGH = "BREAKTHROUGH"
    TIMEOUT = "TIMEOUT"

    @property
    def is_terminal(self) -> bool:
        return self is not Outcome.RUNNING


def _frozen_vec(v: Sequence[float]) -> np.ndarray:
    """Копия вектора, защищённая от записи."""
    arr = np.array(v, dtype=float)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class AgentState:
    """Состояние одного участника: позиция, скорость, роль, ограничение скорости.

    Поля id и position совместимы с Drone, поэтому снимок можно передавать
    в CollisionAvoidance так же, как дрон.
    """

    id: int
    role: str
    position: np.ndarray
    velocity: np.ndarray
    max_velocity: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _frozen_vec(self.position))
        object.__setattr__(self, "velocity", _frozen_vec(self.velocity))

    @property
    def x(self) -> float:
        return float(self.position[0])

    @property
    def y(self) -> float:
        return float(self.position[1])

    @property
    def z(self) -> float:
        return float(self.position[2])


@dataclass(frozen=True)
class GameState:
    """Снимок всей игры в момент t."""

    t: float
    intruder: AgentState
    interceptors: Tuple[AgentState, ...]
    goal: np.ndarray
    goal_radius: float
    capture_radius: float
    obstacles: Tuple[Obstacle, ...]
    outcome: Outcome = Outcome.RUNNING

    def __post_init__(self) -> None:
        object.__setattr__(self, "goal", _frozen_vec(self.goal))
        object.__setattr__(self, "interceptors", tuple(self.interceptors))
        object.__setattr__(self, "obstacles", tuple(self.obstacles))

    @property
    def agents(self) -> Tuple[AgentState, ...]:
        """Все участники: нарушитель первым, затем перехватчики."""
        return (self.intruder,) + self.interceptors

    def agent(self, agent_id: int) -> AgentState:
        for a in self.agents:
            if a.id == agent_id:
                return a
        raise KeyError(agent_id)

    def intruder_goal_distance(self) -> float:
        return float(np.linalg.norm(self.intruder.position - self.goal))

    def interceptor_distances(self) -> Dict[int, float]:
        """Расстояние от каждого перехватчика до нарушителя."""
        p = self.intruder.position
        return {a.id: float(np.linalg.norm(a.position - p)) for a in self.interceptors}

    def nearest_interceptor(self) -> Tuple[Optional[int], float]:
        """(id, расстояние) ближайшего к нарушителю перехватчика."""
        dists = self.interceptor_distances()
        if not dists:
            return None, float("inf")
        best = min(dists, key=lambda k: (dists[k], k))
        return best, dists[best]
