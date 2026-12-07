"""Стратегии прицеливания: точка, куда летит перехватчик в своей роли."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ...config import Config
from ...core.types import AgentState, Vec3
from ..types import Prediction, Role, TargetEstimate


class AimStrategy(Protocol):
    def aim(
        self, drone: AgentState, estimate: TargetEstimate, prediction: Prediction, role: Role
    ) -> Vec3: ...


def intercept_point(
    p: Vec3, v_p: float, pred: Prediction, m: int, r_capture: float
) -> tuple[Vec3, float, bool]:
    """Точка Аполлония: самая ранняя точка гипотезы m, куда перехватчик из p успевает не позже X.

    Условие: |Q - p| - r_capture <= v_p * tau(Q), tau — время X до Q по прогнозу.
    Возвращает (Q, время подлёта, успевает ли). Если нигде не успевает — точка с наименьшим опозданием.
    """
    T = int(pred.valid[m])
    traj = pred.trajectories[m, :T]
    taus = np.arange(T) * pred.dt
    need = (np.linalg.norm(traj - p, axis=1) - r_capture) / v_p  # время подлёта до окрестности точки
    slack = taus - need
    ok = np.nonzero(slack >= 0)[0]
    if len(ok):
        j = int(ok[0])
        if j == 0:
            q = traj[0]
        else:  # уточняем между отсчётами j-1 (не успеваем) и j (успеваем)
            f = -slack[j - 1] / (slack[j] - slack[j - 1])
            q = traj[j - 1] + f * (traj[j] - traj[j - 1])
        return q.copy(), float(np.linalg.norm(q - p) / v_p), True
    j = int(np.argmax(slack))
    return traj[j].copy(), float(np.linalg.norm(traj[j] - p) / v_p), False


class PurePursuit:
    """Погоня: лететь в текущее положение X."""

    def aim(self, drone, estimate, prediction, role):
        return estimate.pos.copy()


class ProportionalNavigation:
    """Пропорциональная навигация: ускорение a = N · Vc · (Ω × r̂), Ω = (r × v_rel) / |r|².

    Возвращает точку на луче желаемой скорости (v + a·τ), чтобы работать с навигатором «в точку».
    """

    def __init__(self, v_p: float, gain: float, horizon: float):
        self.v_p, self.N, self.tau = v_p, gain, horizon

    def aim(self, drone, estimate, prediction, role):
        r = estimate.pos - drone.pos
        R = float(np.linalg.norm(r))
        speed = float(np.linalg.norm(drone.vel))
        if R < 1e-6 or speed < 0.5:  # из покоя — погоня
            return estimate.pos.copy()
        rh = r / R
        v_rel = estimate.vel - drone.vel
        closing = max(-float(rh @ v_rel), 0.0)
        omega = np.cross(r, v_rel) / (R * R)
        a = self.N * closing * np.cross(omega, rh)
        v_des = drone.vel + a * self.tau
        n = float(np.linalg.norm(v_des))
        if n < 1e-6:
            return estimate.pos.copy()
        return drone.pos + v_des / n * max(R, 10.0)


class LeadPursuit:
    """Упреждение: точка главной гипотезы через `lead_time` секунд (не дальше, чем лететь до X)."""

    def __init__(self, v_p: float, lead_time: float):
        self.v_p, self.lead = v_p, lead_time

    def aim(self, drone, estimate, prediction, role):
        m = role.hypothesis if role.hypothesis is not None else prediction.main
        dist = float(np.linalg.norm(estimate.pos - drone.pos))
        return prediction.position_at(m, min(self.lead, dist / self.v_p))


class Apollonius:
    """Точка перехвата на прогнозном пути своей гипотезы (окружность Аполлония)."""

    def __init__(self, v_p: float, r_capture: float):
        self.v_p, self.r_c = v_p, r_capture

    def aim(self, drone, estimate, prediction, role):
        m = role.hypothesis if role.hypothesis is not None else prediction.main
        q, _, _ = intercept_point(drone.pos, self.v_p, prediction, m, self.r_c)
        return q


def make_aim(name: str, cfg: Config) -> AimStrategy:
    v_p = cfg.evader.dynamics.v_max * cfg.swarm.speed_ratio
    a = cfg.swarm.controller.aim
    if name == "pure_pursuit":
        return PurePursuit()
    if name == "pn":
        return ProportionalNavigation(v_p, a.pn_gain, a.pn_horizon)
    if name == "lead":
        return LeadPursuit(v_p, a.lead_time)
    if name == "apollonius":
        return Apollonius(v_p, cfg.game.r_capture)
    raise ValueError(f"неизвестная стратегия прицеливания: {name}")
