"""Линейное программирование ORCA (по алгоритму RVO2, van den Berg et al.), 2D."""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-5


def _det(a, b) -> float:
    return a[0] * b[1] - a[1] * b[0]


class Line:
    __slots__ = ("direction", "point")

    def __init__(self, point, direction):
        self.point = np.asarray(point, float)
        self.direction = np.asarray(direction, float)


def orca_line(rel_pos, rel_vel, cur_vel, combined_r: float, horizon: float, dt: float) -> Line:
    """Полуплоскость допустимых скоростей относительно одного соседа (ответственность 0.5)."""
    dist_sq = float(rel_pos @ rel_pos)
    r_sq = combined_r**2
    inv_h = 1.0 / horizon
    if dist_sq > r_sq:  # столкновения пока нет
        w = rel_vel - inv_h * rel_pos
        w_sq = float(w @ w)
        dot1 = float(w @ rel_pos)
        if dot1 < 0.0 and dot1 * dot1 > r_sq * w_sq:  # проекция на срезанную окружность
            wl = math.sqrt(w_sq)
            unit_w = w / wl
            direction = np.array([unit_w[1], -unit_w[0]])
            u = (combined_r * inv_h - wl) * unit_w
        else:  # проекция на боковую грань конуса
            leg = math.sqrt(dist_sq - r_sq)
            if _det(rel_pos, w) > 0.0:
                direction = (
                    np.array(
                        [
                            rel_pos[0] * leg - rel_pos[1] * combined_r,
                            rel_pos[0] * combined_r + rel_pos[1] * leg,
                        ]
                    )
                    / dist_sq
                )
            else:
                direction = (
                    -np.array(
                        [
                            rel_pos[0] * leg + rel_pos[1] * combined_r,
                            -rel_pos[0] * combined_r + rel_pos[1] * leg,
                        ]
                    )
                    / dist_sq
                )
            u = float(rel_vel @ direction) * direction - rel_vel
    else:  # уже пересеклись: расходимся за один шаг
        inv_dt = 1.0 / dt
        w = rel_vel - inv_dt * rel_pos
        wl = float(np.linalg.norm(w))
        if wl < 1e-9:
            w, wl = np.array([1.0, 0.0]), 1.0
        unit_w = w / wl
        direction = np.array([unit_w[1], -unit_w[0]])
        u = (combined_r * inv_dt - wl) * unit_w
    return Line(cur_vel + 0.5 * u, direction)


def _lp1(lines, i, radius, opt, direction_opt) -> np.ndarray | None:
    li = lines[i]
    dot = float(li.point @ li.direction)
    disc = dot * dot + radius * radius - float(li.point @ li.point)
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    t_left, t_right = -dot - sq, -dot + sq
    for j in range(i):
        den = _det(li.direction, lines[j].direction)
        num = _det(lines[j].direction, li.point - lines[j].point)
        if abs(den) <= EPS:
            if num < 0.0:
                return None
            continue
        t = num / den
        if den >= 0.0:
            t_right = min(t_right, t)
        else:
            t_left = max(t_left, t)
        if t_left > t_right:
            return None
    if direction_opt:
        t = t_right if float(opt @ li.direction) > 0.0 else t_left
    else:
        t = float(li.direction @ (opt - li.point))
        t = min(max(t, t_left), t_right)
    return li.point + t * li.direction


def _lp2(lines, radius, opt, direction_opt) -> tuple[int, np.ndarray]:
    if direction_opt:
        res = opt * radius
    elif float(opt @ opt) > radius * radius:
        res = opt / np.linalg.norm(opt) * radius
    else:
        res = opt.copy()
    for i, li in enumerate(lines):
        if _det(li.direction, li.point - res) > 0.0:
            new = _lp1(lines, i, radius, opt, direction_opt)
            if new is None:
                return i, res
            res = new
    return len(lines), res


def _lp3(lines, n_hard, begin, radius, res) -> np.ndarray:
    dist = 0.0
    for i in range(begin, len(lines)):
        li = lines[i]
        if _det(li.direction, li.point - res) > dist:
            proj: list[Line] = list(lines[:n_hard])
            for j in range(n_hard, i):
                lj = lines[j]
                det = _det(li.direction, lj.direction)
                if abs(det) <= EPS:
                    if float(li.direction @ lj.direction) > 0.0:
                        continue
                    point = 0.5 * (li.point + lj.point)
                else:
                    point = li.point + (_det(lj.direction, li.point - lj.point) / det) * li.direction
                d = lj.direction - li.direction
                proj.append(Line(point, d / np.linalg.norm(d)))
            fail, new = _lp2(proj, radius, np.array([-li.direction[1], li.direction[0]]), True)
            if fail >= len(proj):
                res = new
            dist = _det(li.direction, li.point - res)
    return res


def solve_orca(lines: list[Line], max_speed: float, pref_vel: np.ndarray, n_hard: int = 0) -> np.ndarray:
    """Скорость, ближайшая к предпочтительной среди допустимых ORCA-ограничениями.

    Первые `n_hard` линий (препятствия) — жёсткие: при несовместности ослабляются остальные."""
    fail, res = _lp2(lines, max_speed, pref_vel, False)
    if fail < len(lines):
        res = _lp3(lines, n_hard, fail, max_speed, res)
    return res
