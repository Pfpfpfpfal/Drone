"""Модель дрона: материальная точка с ограничениями скорости, ускорения и скорости поворота."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import AgentState, Vec3

_EPS = 1e-9


@dataclass(frozen=True)
class PointMassDynamics:
    v_max: float  # макс. горизонтальная скорость, м/с
    a_max: float  # макс. модуль ускорения (3D), м/с²
    max_turn_rate: float  # макс. скорость поворота горизонтального вектора скорости, рад/с
    vz_max: float = 0.0  # макс. вертикальная скорость; 0 => режим 2.5D (z = const)
    dt: float = 0.05

    def limit_velocity(self, v: Vec3) -> Vec3:
        """Обрезать желаемую скорость до допустимого множества."""
        v = np.array(v, dtype=np.float64)
        h = float(np.hypot(v[0], v[1]))
        if h > self.v_max:
            v[:2] *= self.v_max / h
        v[2] = float(np.clip(v[2], -self.vz_max, self.vz_max))
        return v

    def step(self, state: AgentState, cmd_vel: Vec3) -> AgentState:
        """Один шаг dt: желаемая скорость -> реальная скорость и позиция."""
        v0 = state.vel
        v_des = self.limit_velocity(cmd_vel)

        # ограничение ускорения
        dv = v_des - v0
        dv_norm = float(np.linalg.norm(dv))
        max_dv = self.a_max * self.dt
        if dv_norm > max_dv:
            dv *= max_dv / dv_norm
        v1 = v0 + dv

        # ограничение скорости поворота (только горизонталь)
        h0 = float(np.hypot(v0[0], v0[1]))
        h1 = float(np.hypot(v1[0], v1[1]))
        if h0 > _EPS and h1 > _EPS:
            a0 = np.arctan2(v0[1], v0[0])
            a1 = np.arctan2(v1[1], v1[0])
            dang = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
            lim = self.max_turn_rate * self.dt
            if abs(dang) > lim:
                a = a0 + np.sign(dang) * lim
                v1 = np.array([h1 * np.cos(a), h1 * np.sin(a), v1[2]])

        return AgentState(state.pos + v1 * self.dt, v1, state.alive)
