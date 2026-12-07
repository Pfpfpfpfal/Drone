"""Байесовское распознавание цели.

P(Gk | путь) ∝ P(Gk) · exp(-β · (пройдено + d_k(x) - d_k(S))),
где d_k — стоимость кратчайшего пути до Gk (поле расстояний A*), S — первая замеченная позиция X.
Лишняя стоимость = насколько путь X «хуже оптимального» для цели k.
Гипотезы-траектории — кратчайшие пути A* от X к каждой Gk; вес гипотезы = P(Gk).

Без списка целей (`candidates=None`): продление скорости + «наиболее открытые направления».
"""

from __future__ import annotations

import numpy as np

from ...config import Config
from ...core.geometry import box_exit_fraction
from ...core.polyline import Polyline
from ...core.types import Goal
from ...world.grid import OccupancyGrid
from ...world.world import World
from ..types import Prediction, TargetEstimate


class BayesianGoalPredictor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pc = cfg.swarm.controller.prediction
        self.T = int(round(self.pc.horizon / self.pc.dt)) + 1
        self.v_pred = cfg.evader.dynamics.v_max  # X предполагается движущимся с максимальной скоростью
        self.r = cfg.game.drone_radius

    # ------------------------------------------------------------------
    def reset(self, world: World, candidates: list[Goal] | None = None) -> None:
        self.world = world
        self.goals = candidates
        self._lo = np.full(3, self.r)
        self._hi = world.size - self.r
        self._start: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self._travelled = 0.0
        self._last_plan = -np.inf
        self._paths: list[Polyline | None] = []
        self.probs: np.ndarray | None = None
        if candidates is not None:
            self.grid = OccupancyGrid.from_world(
                world, self.cfg.world.grid_res, self.pc.margin, world.flight_z
            )
            self._d_start = np.array(
                [self.grid.cost_to_go(g.pos[:2], world.evader_start[:2]) for g in candidates]
            )
            self._prior = np.full(len(candidates), 1.0 / len(candidates))

    # ------------------------------------------------------------------
    def _update_probs(self, est: TargetEstimate) -> np.ndarray:
        d_now = np.array([self.grid.cost_to_go(g.pos[:2], est.pos[:2]) for g in self.goals])
        d_now = np.where(np.isfinite(d_now), d_now, 1e6)
        extra = self._travelled + d_now - self._d0
        logp = np.log(self._prior) - self.pc.beta * (extra - extra.min())
        p = np.exp(logp - logp.max())
        return p / p.sum()

    def _sample(self, poly: Polyline, est: TargetEstimate) -> tuple[np.ndarray, int]:
        """Траектория по ломаной: X идёт с `v_pred` от проекции текущего положения."""
        s0 = poly.project(est.pos[:2])
        s = s0 + self.v_pred * np.arange(self.T) * self.pc.dt
        xy = poly.sample(s)
        traj = np.hstack([xy, np.full((self.T, 1), est.pos[2])])
        valid = int(np.clip(np.ceil((poly.length - s0) / (self.v_pred * self.pc.dt)) + 1, 2, self.T))
        return traj, valid

    def _replan(self, est: TargetEstimate) -> None:
        self._paths = []
        for g in self.goals:
            path = self.grid.plan(est.pos[:2], g.pos[:2], smooth=True)
            if path is None:
                path = np.array([est.pos[:2], g.pos[:2]])
            self._paths.append(Polyline(path))

    # ------------------------------------------------------------------
    def update(self, est: TargetEstimate, t: float) -> Prediction:
        if self._start is None:
            self._start, self._last = est.pos.copy(), est.pos.copy()
            if self.goals is not None:
                self._d0 = np.array([self.grid.cost_to_go(g.pos[:2], est.pos[:2]) for g in self.goals])
        self._travelled += float(np.linalg.norm(est.pos - self._last))
        self._last = est.pos.copy()
        if self.goals is None:
            return self._open_prediction(est)

        self.probs = self._update_probs(est)
        if t - self._last_plan >= self.pc.replan_interval or not self._paths:
            self._last_plan = t
            self._replan(est)
        trajs, valid = zip(*(self._sample(p, est) for p in self._paths), strict=True)
        return Prediction(
            np.array(trajs),
            self.probs.copy(),
            self.pc.dt,
            np.array(valid),
            self.probs.copy(),
            np.arange(len(self.goals)),
        )

    # ------------------------------------------------------------------ без списка целей
    def _line(self, est: TargetEstimate, direction: np.ndarray, length: float) -> tuple[np.ndarray, int]:
        end = est.pos + direction * length
        poly = Polyline(np.array([est.pos[:2], end[:2]]))
        traj, valid = self._sample(poly, est)
        return traj, valid

    def _open_prediction(self, est: TargetEstimate) -> Prediction:
        reach = self.v_pred * self.pc.horizon
        speed = float(np.hypot(*est.vel[:2]))
        h = np.arctan2(est.vel[1], est.vel[0]) if speed > 0.5 else 0.0
        trajs, valid, w = [], [], []
        cv = est.pos[None] + est.vel[None] * (np.arange(self.T) * self.pc.dt)[:, None]
        s_exit = box_exit_fraction(est.pos, cv[-1], self._lo, self._hi)
        n_cv = self.T if s_exit is None else max(int(s_exit * (self.T - 1)) + 1, 2)
        cv[n_cv:] = cv[n_cv - 1]
        trajs.append(cv)
        valid.append(n_cv)
        w.append(0.5)
        if self.pc.open_dirs > 0 and speed > 0.5:
            ang = h + np.linspace(-np.pi / 2, np.pi / 2, self.pc.n_rays)
            dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1)
            free = np.minimum(self.world.raycast(est.pos, dirs, reach), reach)
            peaks = [
                i
                for i in range(len(free))
                if free[i] >= free[max(i - 1, 0)] and free[i] >= free[min(i + 1, len(free) - 1)]
            ]
            peaks.sort(key=lambda i: -free[i])
            chosen: list[int] = []
            for i in peaks:  # разные направления: не ближе 20° друг к другу и к текущему курсу
                if abs(ang[i] - h) > np.deg2rad(20) and all(
                    abs(ang[i] - ang[j]) > np.deg2rad(20) for j in chosen
                ):
                    chosen.append(i)
                if len(chosen) == self.pc.open_dirs:
                    break
            tot = sum(free[i] for i in chosen) or 1.0
            for i in chosen:
                tr, vl = self._line(est, dirs[i], float(free[i]))
                trajs.append(tr)
                valid.append(vl)
                w.append(0.5 * free[i] / tot)
        w = np.array(w) / np.sum(w)
        return Prediction(np.array(trajs), w, self.pc.dt, np.array(valid), None, -np.ones(len(w), int))
