"""ORCA: безостановочное расхождение дронов (линейное программирование по полуплоскостям)."""

from __future__ import annotations

import numpy as np

from ...core.types import AgentState, Vec3
from .base import Neighbor, SubgoalNavigator
from .orca_lp import Line, orca_line, solve_orca


class ORCANavigator(SubgoalNavigator):
    def command(self, i: int, drone: AgentState, aim: Vec3, neighbors: list[Neighbor], t: float) -> Vec3:
        pref = self.preferred(i, drone, aim, t)
        nc = self.nc
        combined = 2 * self.r + nc.orca_margin
        lines = []
        # препятствие рядом — жёсткое ограничение: скорость внутрь не больше зазора / горизонт
        c, n = self._clearance_normal(drone.pos)
        if c < self.r + nc.avoid_range:
            vmin = -max(c - self.r - 0.1, 0.0) / nc.orca_obstacle_horizon
            lines.append(Line(vmin * n[:2], np.array([n[1], -n[0]])))
        n_hard = len(lines)
        for nb in neighbors:
            rel = (nb.pos - drone.pos)[:2]
            if float(np.linalg.norm(rel)) > nc.orca_neighbor_dist:
                continue
            lines.append(
                orca_line(
                    rel, (drone.vel - nb.vel)[:2], drone.vel[:2], combined, nc.orca_horizon, self.cfg.game.dt
                )
            )
        if not lines:
            return self.make_safe(drone, pref)
        v2 = solve_orca(lines, self.v_max, pref[:2], n_hard)
        return self.make_safe(drone, np.array([v2[0], v2[1], pref[2]]))
