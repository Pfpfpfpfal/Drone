"""Распределение ролей венгерским алгоритмом.

Слоты: `n_trackers` трекеров (ведут X) и блокеры, закрывающие гипотезы прогноза: число блокеров
на гипотезу ∝ её весу (минимум 1 у гипотез с весом выше порога). Стоимость назначения — время подлёта:
до X (трекер) или до точки Аполлония на гипотезе (блокер). Пересчёт раз в `interval` секунд;
гистерезис не даёт ролям «дребезжать»: новое назначение принимается, только если заметно дешевле старого.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ...config import Config
from ..aiming.strategies import intercept_point
from ..types import Prediction, Role, SwarmObs

LATE_PENALTY = 5.0  # с за каждую секунду опоздания в точку, куда перехватчик не успевает


class HungarianRoleAllocator:
    def __init__(self, cfg: Config):
        self.rc = cfg.swarm.controller.roles
        self.v_p = cfg.evader.dynamics.v_max * cfg.swarm.speed_ratio
        self.r_c = cfg.game.r_capture
        self.reset()

    def reset(self) -> None:
        self._last_t = -np.inf
        self._counts: np.ndarray | None = None  # блокеров на гипотезу
        self._assign: dict[int, Role] = {}
        self._alive: tuple[int, ...] = ()
        self._active: set[int] = set()  # гипотезы выше порога (с гистерезисом)
        self.switches = 0  # сколько раз назначение менялось (для проверки «дребезга»)

    # ---------------------------------------------------------------- квоты блокеров
    def _quota(self, w: np.ndarray, n_blockers: int) -> np.ndarray:
        """Число блокеров на гипотезу: ∝ весу, минимум 1 у активных; «липкое» относительно прошлого."""
        M = len(w)
        on, off = self.rc.hyp_threshold, 0.5 * self.rc.hyp_threshold
        self._active = {m for m in range(M) if w[m] > on or (m in self._active and w[m] > off)}
        if not self._active and M:
            self._active = {int(np.argmax(w))}
        ideal = np.zeros(M)
        act = sorted(self._active, key=lambda m: -w[m])
        if n_blockers == 0:
            return np.zeros(M, int)
        if len(act) > n_blockers:  # блокеров меньше, чем гипотез: берём самые вероятные
            act = act[:n_blockers]
        ww = np.array([w[m] for m in act])
        ww = ww / ww.sum()
        ideal[act] = ww * n_blockers
        if self._counts is not None and len(self._counts) == M and self._counts.sum() == n_blockers:
            if np.all(np.abs(ideal - self._counts) <= 1.0) and np.all(self._counts[act] >= 1):
                return self._counts
        counts = np.zeros(M, int)
        counts[act] = 1  # минимум по одному
        left = n_blockers - counts.sum()
        extra = ideal - counts
        mask = np.full(M, -np.inf)
        mask[act] = 0.0
        for _ in range(left):  # метод наибольших остатков (только по активным гипотезам)
            m = int(np.argmax(extra + mask))
            counts[m] += 1
            extra[m] -= 1
        return counts

    # ---------------------------------------------------------------- стоимости
    def _cost(self, obs: SwarmObs, pred: Prediction, idx: list[int], slots: list[Role]) -> np.ndarray:
        C = np.zeros((len(idx), len(slots)))
        for a, i in enumerate(idx):
            p = obs.drones[i].pos
            to_x = float(np.linalg.norm(obs.estimate.pos - p)) / self.v_p
            cache: dict[int, float] = {}
            for b, role in enumerate(slots):
                if role.kind == "tracker":
                    C[a, b] = to_x
                else:
                    m = role.hypothesis
                    if m not in cache:
                        q, t_arr, ok = intercept_point(p, self.v_p, pred, m, self.r_c)
                        late = 0.0 if ok else max(t_arr - self._tau_of(pred, m, q), 0.0)
                        cache[m] = t_arr + LATE_PENALTY * late
                    C[a, b] = cache[m]
        return C

    @staticmethod
    def _tau_of(pred: Prediction, m: int, q: np.ndarray) -> float:
        T = int(pred.valid[m])
        j = int(np.argmin(np.linalg.norm(pred.trajectories[m, :T] - q, axis=1)))
        return j * pred.dt

    # ---------------------------------------------------------------- основной вызов
    def assign(self, obs: SwarmObs, pred: Prediction) -> dict[int, Role]:
        idx = obs.alive_idx()
        if not idx:
            return {}
        alive = tuple(idx)
        due = obs.t - self._last_t >= self.rc.interval or alive != self._alive or not self._assign
        if not due:
            return self._assign
        self._last_t = obs.t

        n_tr = min(self.rc.n_trackers, len(idx))
        main = pred.main
        slots = [Role("tracker", main)] * n_tr
        counts = self._quota(pred.weights, len(idx) - n_tr)
        for m, c in enumerate(counts):
            slots += [Role("blocker", m)] * int(c)
        C = self._cost(obs, pred, idx, slots)
        rows, cols = linear_sum_assignment(C)
        new = {idx[r]: slots[c] for r, c in zip(rows, cols, strict=True)}
        new_cost = float(C[rows, cols].sum())

        # гистерезис: оставляем старое назначение, если оно допустимо и не сильно хуже
        if (
            self._assign
            and alive == self._alive
            and self._counts is not None
            and np.array_equal(counts, self._counts)
        ):
            slot_pos = {}
            for b, role in enumerate(slots):
                slot_pos.setdefault((role.kind, role.hypothesis), []).append(b)
            old_cost, used, ok = 0.0, set(), True
            for a, i in enumerate(idx):
                key = (
                    self._assign[i].kind,
                    self._assign[i].hypothesis if self._assign[i].kind == "blocker" else main,
                )
                free = [b for b in slot_pos.get(key, []) if b not in used]
                if not free:
                    ok = False
                    break
                used.add(free[0])
                old_cost += C[a, free[0]]
            if ok and new_cost > (1 - self.rc.hysteresis) * old_cost:
                kept = {
                    i: Role(r.kind, main if r.kind == "tracker" else r.hypothesis)
                    for i, r in self._assign.items()
                }
                self._assign = kept
                return kept
        if {i: (r.kind, r.hypothesis) for i, r in new.items()} != {
            i: (r.kind, r.hypothesis) for i, r in self._assign.items()
        }:
            self.switches += 1
        self._assign, self._alive, self._counts = new, alive, counts
        return new


class NoRoles:
    """Без распределения: все дроны — трекеры главной гипотезы."""

    def reset(self) -> None:
        pass

    def assign(self, obs: SwarmObs, pred: Prediction) -> dict[int, Role]:
        return {i: Role("tracker", pred.main) for i in obs.alive_idx()}
