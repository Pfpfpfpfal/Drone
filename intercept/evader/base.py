"""Интерфейс политики X и общая база «следование по пути» для классических нарушителей."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..config import Config
from ..core.types import Vec3
from ..world.grid import OccupancyGrid
from ..world.world import World
from .style import NoiseProcess, Style, sample_style


@dataclass
class EvaderObs:
    """Что видит X: свои позиция и скорость, время и позиции живых перехватчиков."""

    pos: Vec3
    vel: Vec3
    t: float
    pursuers: np.ndarray  # (m, 3)


class EvaderPolicy(Protocol):
    def reset(
        self, world: World, goal_index: int | None = None, rng: np.random.Generator | None = None
    ) -> None: ...

    def act(self, obs: EvaderObs) -> Vec3:
        """Желаемая скорость (3,)."""
        ...


class PathPolicy:
    """База: строит путь (`build_path`) и следует по нему pure pursuit'ом.

    Следование: динамическое упреждение (укорачивается, если прямая к точке цепляет препятствие),
    локальное отталкивание от препятствий, замедление в поворотах и в узких проходах,
    коррелированный шум курса и скорости (стиль, Б4).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ecfg = cfg.evader
        self.v_max = cfg.evader.dynamics.v_max
        self.dt = cfg.game.dt
        self.r_drone = cfg.game.drone_radius
        self.r_capture = cfg.game.r_capture
        self.grid: OccupancyGrid | None = None
        self.path: np.ndarray | None = None

    # ---------------------------------------------------------------- reset
    def reset(
        self, world: World, goal_index: int | None = None, rng: np.random.Generator | None = None
    ) -> None:
        self.world = world
        self.rng = rng if rng is not None else np.random.default_rng()
        self.goal_index = world.goal_true if goal_index is None else goal_index
        self.goal = world.goals[self.goal_index].pos.copy()
        self.style: Style = sample_style(self.ecfg.style_randomization, self.ecfg.lookahead, self.rng)
        tau = self.ecfg.style_randomization.noise_tau
        self._heading_noise = NoiseProcess(self.style.heading_noise, tau, self.dt, self.rng)
        self._speed_noise = NoiseProcess(self.style.speed_noise, tau, self.dt, self.rng)
        self._obst = world.obstacle_set.inflated(self.r_drone + self.ecfg.safety_margin)
        self._obst_hard = world.obstacle_set.inflated(self.r_drone)
        self._speed_cap = 1.0
        self.z = float(world.evader_start[2])
        self.set_path(self.build_path())

    def build_path(self) -> np.ndarray:  # (n, 2)
        raise NotImplementedError

    # --------------------------------------------------------------- планирование
    def grid_for(self, start_xy, goals_xy) -> OccupancyGrid:
        """Сетка с наибольшим запасом облёта, на которой есть пути от start до всех goals."""
        for m in sorted(self.ecfg.plan_margins, reverse=True):
            g = OccupancyGrid.from_world(self.world, self.cfg.world.grid_res, m, self.z)
            if all(g.plan(start_xy, goal, smooth=False) is not None for goal in goals_xy):
                # узкий проход (малый запас) — летим медленнее
                self._speed_cap = float(np.clip((m - self.r_drone) / 1.0, self.ecfg.min_speed_frac, 1.0))
                self.grid = g
                return g
        raise RuntimeError("нет пути к цели")

    def set_path(self, path_xy: np.ndarray) -> None:
        self.path = np.hstack([path_xy, np.full((len(path_xy), 1), self.z)])
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self._cum = np.concatenate([[0.0], np.cumsum(seg)])
        self._s = 0.0
        # угол поворота пути в каждой внутренней вершине (для замедления перед поворотом)
        hd = np.arctan2(np.diff(self.path[:, 1]), np.diff(self.path[:, 0]))
        self._vertex_turn = (
            np.abs((np.diff(hd) + np.pi) % (2 * np.pi) - np.pi) if len(hd) > 1 else np.zeros(0)
        )
        self._vertex_s = self._cum[1:-1]

    def _preview_turn(self, horizon: float) -> float:
        """Суммарный поворот пути на ближайших `horizon` метрах, рад."""
        m = (self._vertex_s > self._s) & (self._vertex_s <= self._s + horizon)
        return float(self._vertex_turn[m].sum())

    # --------------------------------------------------------------- следование
    def _project(self, pos: Vec3) -> float:
        best_s, best_d = self._s, np.inf
        i0 = int(np.searchsorted(self._cum, self._s, side="right")) - 1
        for i in range(max(i0, 0), min(i0 + 6, len(self.path) - 1)):
            a, b = self.path[i], self.path[i + 1]
            ab = b - a
            L2 = float(ab @ ab)
            u = 0.0 if L2 < 1e-12 else float(np.clip((pos - a) @ ab / L2, 0, 1))
            d = float(np.linalg.norm(pos - (a + u * ab)))
            if d < best_d:
                best_d, best_s = d, self._cum[i] + u * np.sqrt(L2)
        return max(best_s, self._s)

    def _point_at(self, s: float) -> Vec3:
        s = min(s, self._cum[-1])
        i = min(int(np.searchsorted(self._cum, s, side="right")) - 1, len(self.path) - 2)
        seg = self._cum[i + 1] - self._cum[i]
        u = 0.0 if seg < 1e-12 else (s - self._cum[i]) / seg
        return self.path[i] + u * (self.path[i + 1] - self.path[i])

    def _pick_target(self, pos: Vec3) -> Vec3:
        """Точка на пути впереди; упреждение сокращается, пока прямая до неё не станет свободной."""
        for frac in (1.0, 0.6, 0.35, 0.2):
            tgt = self._point_at(self._s + frac * self.style.lookahead)
            if not self._obst.segment_intersects(pos, tgt):
                return tgt
        return tgt

    def _obstacle_push(self, pos: Vec3) -> Vec3:
        """Единичный вектор от ближайшего препятствия, умноженный на силу (0..1)."""
        e = 0.2
        pts = pos + np.array([[0, 0, 0], [e, 0, 0], [-e, 0, 0], [0, e, 0], [0, -e, 0]])
        d = self.world.obstacle_set.sdf(pts)
        if not np.isfinite(d[0]) or d[0] >= self.ecfg.avoid_range:
            return np.zeros(3)
        n = np.array([d[1] - d[2], d[3] - d[4], 0.0]) / (2 * e)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            return np.zeros(3)
        return n / nn * float(np.clip(1 - d[0] / self.ecfg.avoid_range, 0, 1))

    def _brake_limit(self, pos: Vec3, vel: Vec3) -> float:
        """Максимальная скорость, при которой дрон успеет остановиться до препятствия по курсу."""
        h = float(np.hypot(vel[0], vel[1]))
        if h < 0.5:
            return np.inf
        a_brake = self.cfg.evader.dynamics.a_max * self.ecfg.brake_decel_frac
        reach = h * h / (2 * a_brake) + 2.0 * self.r_drone  # дальше можно не смотреть
        t = self._obst_hard.raycast(pos, np.array([[vel[0] / h, vel[1] / h, 0.0]]), reach)[0]
        if not np.isfinite(t):
            return np.inf
        return float(np.sqrt(2 * a_brake * max(t, 0.0)))

    def act(self, obs: EvaderObs, push: Vec3 | None = None) -> Vec3:
        pos, vel, ec = obs.pos, obs.vel, self.ecfg
        self._s = self._project(pos)
        d = self._pick_target(pos) - pos
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return np.zeros(3)
        d = d / n + ec.avoid_gain * self._obstacle_push(pos)
        if push is not None:
            d = d + push
        d[2] = 0.0 if abs(d[2]) < 1e-9 else d[2]
        d /= max(float(np.linalg.norm(d)), 1e-9)

        speed = self.v_max * self.style.speed * self._speed_cap
        h = float(np.hypot(vel[0], vel[1]))
        if h > 1.0 and ec.turn_slowdown > 0:
            alpha = np.arccos(np.clip(float(vel[:2] @ d[:2]) / (h * np.hypot(d[0], d[1]) + 1e-9), -1, 1))
            speed *= float(np.clip(1 - ec.turn_slowdown * alpha / (np.pi / 2), ec.min_speed_frac, 1.0))
        # замедление заранее — перед поворотом пути
        turn = self._preview_turn(2 * self.style.lookahead)
        speed *= float(np.clip(1 - ec.turn_slowdown * turn / (np.pi / 2), ec.min_speed_frac, 1.0))
        speed *= float(np.clip(1 + self._speed_noise.step(), 0.5, 1.0))
        speed = min(speed, self._brake_limit(pos, vel))

        th = self._heading_noise.step()  # шум курса: поворот вектора в горизонтали
        if th:
            c, s = np.cos(th), np.sin(th)
            d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        return d * speed
