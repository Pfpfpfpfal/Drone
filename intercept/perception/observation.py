"""Сменные датчики: измерения имеют время съёмки и время доставки."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..config import ObservationConfig
from ..core.types import AgentState
from ..world.world import World


@dataclass
class Measurement:
    pos: np.ndarray
    t: float
    covariance: np.ndarray
    observer: int


class ObservationModel(Protocol):
    def reset(self, world: World, rng: np.random.Generator) -> None: ...
    def observe(self, target: AgentState, drones: list[AgentState], t: float) -> list[Measurement]: ...


class PerfectObservation:
    def reset(self, world: World, rng: np.random.Generator) -> None:
        pass

    def observe(self, target: AgentState, drones: list[AgentState], t: float) -> list[Measurement]:
        return [Measurement(target.pos.copy(), t, np.zeros((3, 3)), -1)]


class NoisyObservation:
    def __init__(self, cfg: ObservationConfig):
        self.cfg = cfg

    def reset(self, world: World, rng: np.random.Generator) -> None:
        self.world, self.rng = world, rng
        self.pending: deque[tuple[float, Measurement]] = deque()

    def observe(self, target: AgentState, drones: list[AgentState], t: float) -> list[Measurement]:
        c = self.cfg
        for i, drone in enumerate(drones):
            if not drone.alive:
                continue
            delta = target.pos - drone.pos
            distance = np.linalg.norm(delta)
            if distance > c.max_range:
                continue
            speed = np.linalg.norm(drone.vel)
            if speed > 1e-9 and distance > 1e-9:
                cosine = np.dot(delta, drone.vel) / (speed * distance)
                if cosine < np.cos(np.deg2rad(c.fov_deg / 2)) - 1e-12:
                    continue
            if c.occlusion and self.world.obstacle_set.segment_hit(drone.pos, target.pos) is not None:
                continue
            if self.rng.random() < c.dropout:
                continue
            m = Measurement(
                target.pos + self.rng.normal(0, c.position_std, 3), t, np.eye(3) * c.position_std**2, i
            )
            self.pending.append((t + c.delay, m))
        delivered = []
        while self.pending and self.pending[0][0] <= t + 1e-9:
            delivered.append(self.pending.popleft()[1])
        return delivered
