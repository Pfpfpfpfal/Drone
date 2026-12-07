"""Базовые типы. Система координат ENU: x — восток, y — север, z — вверх; метры, секунды."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

Vec3 = np.ndarray  # shape (3,), float64


def vec3(x=0.0, y=0.0, z=0.0) -> Vec3:
    return np.array([x, y, z], dtype=np.float64)


@dataclass
class AgentState:
    pos: Vec3 = field(default_factory=vec3)
    vel: Vec3 = field(default_factory=vec3)
    alive: bool = True

    def copy(self) -> AgentState:
        return AgentState(self.pos.copy(), self.vel.copy(), self.alive)


@dataclass(frozen=True)
class Goal:
    pos: Vec3
    radius: float


class Outcome(StrEnum):
    ONGOING = "ongoing"
    CAPTURE = "capture"  # рой поймал X
    BREAKTHROUGH = "breakthrough"  # X достиг G
    TIMEOUT = "timeout"
    CRASH = "crash"  # X разбился (препятствие / граница)

    @property
    def done(self) -> bool:
        return self is not Outcome.ONGOING
