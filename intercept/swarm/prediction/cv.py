"""Нижняя планка: продление текущей скорости."""

from __future__ import annotations

import numpy as np

from ...config import Config
from ...core.geometry import box_exit_fraction
from ...core.types import Goal
from ...world.world import World
from ..types import Prediction, TargetEstimate


class ConstantVelocityPredictor:
    def __init__(self, cfg: Config):
        self.pc = cfg.swarm.controller.prediction
        self.T = int(round(self.pc.horizon / self.pc.dt)) + 1
        self.r = cfg.game.drone_radius

    def reset(self, world: World, candidates: list[Goal] | None = None) -> None:
        self.world = world
        self._lo = np.full(3, self.r)
        self._hi = world.size - self.r

    def update(self, est: TargetEstimate, t: float) -> Prediction:
        taus = np.arange(self.T) * self.pc.dt
        traj = est.pos[None] + est.vel[None] * taus[:, None]
        valid = self.T
        s_exit = box_exit_fraction(est.pos, traj[-1], self._lo, self._hi)
        if s_exit is not None:  # дальше границы мира траектории нет
            valid = max(int(s_exit * (self.T - 1)) + 1, 2)
            traj[valid:] = traj[valid - 1]
        return Prediction(traj[None], np.array([1.0]), self.pc.dt, np.array([valid]), None, np.array([-1]))
