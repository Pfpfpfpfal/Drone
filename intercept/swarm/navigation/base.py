"""Навигаторы роя: из точки прицеливания — в желаемую скорость, с облётом препятствий и соседей."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ...config import Config
from ...core.types import AgentState, Vec3
from ...world.grid import OccupancyGrid
from ...world.world import World


@dataclass
class Neighbor:
    pos: Vec3
    vel: Vec3


class Navigator(Protocol):
    def reset(self, world: World) -> None: ...

    def command(self, i: int, drone: AgentState, aim: Vec3, neighbors: list[Neighbor], t: float) -> Vec3:
        """Желаемая скорость дрона i (3,)."""
        ...


class SubgoalNavigator:
    """База: если до точки прицеливания нет прямой видимости — подцель по пути A*
    (выход из локальных минимумов), плюс отталкивание от препятствий. Соседей учитывают наследники."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.nc = cfg.swarm.controller.navigator
        d = cfg.evader.dynamics
        self.v_max = d.v_max * cfg.swarm.speed_ratio
        self.vz_max = (d.vz_max * cfg.swarm.speed_ratio) if cfg.world.dimension == "3d" else 0.0
        self.r = cfg.game.drone_radius

    def reset(self, world: World) -> None:
        self.world = world
        self._soft = world.obstacle_set.inflated(self.r + self.nc.safety_margin)
        self._hard = world.obstacle_set.inflated(self.r)
        self._grids = [
            OccupancyGrid.from_world(world, self.cfg.world.grid_res, m, world.flight_z)
            for m in self.nc.margins
        ]
        self._plans: dict[
            int, tuple[np.ndarray, float, np.ndarray]
        ] = {}  # i -> (путь, t, aim на момент плана)
        self.replans = 0

    # ---- подцель
    def _subgoal(self, i: int, pos: Vec3, aim: Vec3, t: float) -> Vec3:
        if not self._soft.segment_intersects(pos, aim):
            self._plans.pop(i, None)
            return aim
        plan = self._plans.get(i)
        stale = (
            plan is None
            or t - plan[1] >= self.nc.replan_interval
            or float(np.linalg.norm(plan[2][:2] - aim[:2])) > self.nc.aim_move_replan
        )
        if stale:
            path = None
            for g in self._grids:
                path = g.plan(pos[:2], aim[:2], smooth=True)
                if path is not None:
                    break
            if path is None:
                return aim
            self.replans += 1
            plan = (path, t, aim.copy())
            self._plans[i] = plan
        path = plan[0]
        # самая дальняя вершина пути, видимая прямо отсюда
        for k in range(len(path) - 1, 0, -1):
            wp = np.array([path[k][0], path[k][1], aim[2]])
            if not self._soft.segment_intersects(pos, wp):
                return wp
        return np.array([path[min(1, len(path) - 1)][0], path[min(1, len(path) - 1)][1], aim[2]])

    # ---- препятствия
    def _clearance_normal(self, pos: Vec3) -> tuple[float, Vec3]:
        """Расстояние до ближайшего препятствия и единичная нормаль от него (в горизонтали)."""
        e = 0.2
        pts = pos + np.array([[0, 0, 0], [e, 0, 0], [-e, 0, 0], [0, e, 0], [0, -e, 0]])
        d = self.world.obstacle_set.sdf(pts)
        if not np.isfinite(d[0]):
            return np.inf, np.zeros(3)
        n = np.array([d[1] - d[2], d[3] - d[4], 0.0]) / (2 * e)
        nn = float(np.linalg.norm(n))
        return float(d[0]), (n / nn if nn > 1e-9 else np.zeros(3))

    def _obstacle_push(self, pos: Vec3) -> Vec3:
        c, n = self._clearance_normal(pos)
        if c >= self.nc.avoid_range:
            return np.zeros(3)
        return n * float(np.clip(1 - c / self.nc.avoid_range, 0, 1))

    def make_safe(self, drone: AgentState, v: Vec3) -> Vec3:
        """Последний рубеж: не лететь внутрь препятствия (скольжение вдоль) и успевать тормозить."""
        v = v.copy()
        c, n = self._clearance_normal(drone.pos)
        if c < self.r + self.nc.safety_margin + 0.3:
            vn = float(v @ n)
            if vn < 0:
                v -= vn * n
        a_brake = self.cfg.swarm.a_max * 0.5
        hv = float(np.hypot(v[0], v[1]))
        speed_now = float(np.hypot(drone.vel[0], drone.vel[1]))
        reach = max(hv, speed_now) ** 2 / (2 * a_brake) + 2.0
        lim = np.inf
        for u in (v, drone.vel):  # веер лучей вокруг команды и вокруг текущей скорости
            h = float(np.hypot(u[0], u[1]))
            if h < 0.3:
                continue
            base = np.arctan2(u[1], u[0])
            ang = base + np.deg2rad([-30.0, -15.0, 0.0, 15.0, 30.0])
            dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros(5)], axis=1)
            t = self._hard.raycast(drone.pos, dirs, reach)
            lim = min(
                lim,
                float(np.sqrt(2 * a_brake * max(float(t.min()), 0.0))) if np.isfinite(t.min()) else np.inf,
            )
        if hv > lim:
            v[:2] *= lim / hv
        return v

    def preferred(self, i: int, drone: AgentState, aim: Vec3, t: float) -> Vec3:
        """Предпочтительная скорость: к подцели с замедлением у точки и отталкиванием от препятствий."""
        pos = drone.pos
        sub = self._subgoal(i, pos, aim, t)
        d = sub - pos
        dist_aim = float(np.linalg.norm(aim - pos))
        n = float(np.linalg.norm(d[:2]))
        direction = np.zeros(3) if n < 1e-9 else np.array([d[0] / n, d[1] / n, 0.0])
        direction = direction + self.nc.avoid_gain * self._obstacle_push(pos)
        dn = float(np.linalg.norm(direction))
        if dn > 1.0:
            direction /= dn
        speed = (
            self.v_max * min(1.0, dist_aim / self.nc.arrive_slow_radius)
            if self.nc.arrive_slow_radius > 0
            else self.v_max
        )
        v = direction * speed
        if self.vz_max > 0:
            v[2] = float(np.clip(d[2], -self.vz_max, self.vz_max))
        return v
