"""Б3. Уклоняющийся X: обходит перехватчиков, оказавшихся впереди по курсу.

Над базовым поведением (прямой/хитрый): если перехватчик ближе `r_evade` и впереди по курсу,
(1) путь перепланируется A* с запретной зоной вокруг перехватчиков, (2) добавляется
мгновенное отталкивание от них.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..world.grid import OccupancyGrid
from ..world.world import World
from .base import EvaderObs, PathPolicy


class EvasiveEvader:
    def __init__(self, cfg: Config, base_cls: type[PathPolicy]):
        self.cfg = cfg
        self.ec = cfg.evader.evasive
        self.base = base_cls(cfg)
        self._cos_front = np.cos(np.deg2rad(self.ec.front_half_angle_deg))

    def reset(
        self, world: World, goal_index: int | None = None, rng: np.random.Generator | None = None
    ) -> None:
        self.base.reset(world, goal_index, rng)
        self.world = world
        self._last_replan = -np.inf
        self.replans = 0
        res = self.cfg.world.grid_res
        g = self.base.grid
        xs = (np.arange(g.nx) + 0.5) * res
        ys = (np.arange(g.ny) + 0.5) * res
        self._X, self._Y = np.meshgrid(xs, ys, indexing="ij")

    @property
    def path(self) -> np.ndarray:
        return self.base.path

    def _threats(self, obs: EvaderObs) -> np.ndarray:
        """Перехватчики в радиусе реакции и впереди по курсу."""
        if len(obs.pursuers) == 0:
            return np.zeros((0, 3))
        rel = obs.pursuers - obs.pos
        dist = np.linalg.norm(rel[:, :2], axis=1)
        h = float(np.hypot(*obs.vel[:2]))
        heading = obs.vel[:2] / h if h > 1.0 else self.base._point_at(self.base._s + 1.0)[:2] - obs.pos[:2]
        heading = heading / max(float(np.linalg.norm(heading)), 1e-9)
        cos = rel[:, :2] @ heading / np.maximum(dist, 1e-9)
        return obs.pursuers[(dist < self.ec.r_evade) & (cos > self._cos_front)]

    def _replan(self, obs: EvaderObs, threats: np.ndarray) -> None:
        base = self.base
        r_zone = self.cfg.game.r_capture + self.ec.zone_margin
        occ = base.grid.occ.copy()
        for p in threats:
            occ |= (self._X - p[0]) ** 2 + (self._Y - p[1]) ** 2 < r_zone**2
        grid = OccupancyGrid(occ, base.grid.res, base.grid.z)
        path = grid.plan(obs.pos[:2], base.goal[:2], smooth=True)
        if path is not None:
            base.set_path(path)
            self.replans += 1

    def act(self, obs: EvaderObs):
        threats = self._threats(obs)
        push = None
        if len(threats):
            if obs.t - self._last_replan >= self.ec.replan_interval:
                self._last_replan = obs.t
                self._replan(obs, threats)
            rel = obs.pos - threats  # от перехватчиков
            dist = np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-9)
            w = np.clip(1 - dist / self.ec.r_evade, 0, 1)
            push = self.ec.repulsion_gain * (rel / dist * w).sum(axis=0)
            push[2] = 0.0
        return self.base.act(obs, push)
