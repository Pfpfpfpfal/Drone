"""В6. Теоретическая верхняя граница для прямого X без препятствий (окружности Аполлония).

X летит по отрезку S→G со скоростью v_E. Перехватчик в точке p со скоростью v_P (k = v_P / v_E < 1)
успевает в точку Q пути, если |Q - p| - r_c <= k·|Q - S|; при k < 1 это круг (окружность Аполлония,
расширенная на радиус перехвата). Перехват возможен, если отрезок задевает такую зону хотя бы
у одного перехватчика (до входа X в радиус цели r_G).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TheoryResult:
    intercept: bool  # хватит ли роя для перехвата
    s: float  # ранняя точка перехвата (длина пути от S), inf — нет
    drone: int  # какой перехватчик успевает раньше всех (-1 — никакой)
    slack: float  # запас по длине пути: >0 — перехват возможен с запасом, <0 — не хватает


def theory_intercept(
    start, goal, pursuers, v_e: float, v_p: float, r_capture: float, r_goal: float
) -> TheoryResult:
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    L = float(np.linalg.norm(goal - start)) - r_goal  # до входа в радиус цели
    u = (goal - start) / np.linalg.norm(goal - start)
    k = v_p / v_e
    best_s, best_i, best_slack = np.inf, -1, -np.inf
    for i, p in enumerate(np.asarray(pursuers, float)):
        d = start - p
        # (1 - k²) s² + 2 (u·d - k r_c) s + |d|² - r_c² <= 0, s ∈ [0, L]
        a = 1.0 - k * k
        b = 2.0 * (float(u @ d) - k * r_capture)
        c = float(d @ d) - r_capture**2
        if abs(a) < 1e-12:
            roots = [-c / b] if abs(b) > 1e-12 else []
            lo, hi = (min(roots), np.inf) if roots else (-np.inf, np.inf)
        else:
            disc = b * b - 4 * a * c
            if disc < 0:
                lo, hi = np.inf, -np.inf
            else:
                sq = np.sqrt(disc)
                lo, hi = sorted(((-b - sq) / (2 * a), (-b + sq) / (2 * a)))
        s_hit = max(lo, 0.0)
        ok = s_hit <= min(hi, L)
        # запас: на сколько метров по пути зона заходит внутрь отрезка (отрицательный — зазор до него)
        slack = min(hi, L) - max(lo, 0.0) if hi >= lo else -(abs(lo - hi))
        if ok and s_hit < best_s:
            best_s, best_i = s_hit, i
        best_slack = max(best_slack, slack if hi >= lo else min(L - hi, lo) * -1)
    return TheoryResult(best_i >= 0, float(best_s), best_i, float(best_slack))
