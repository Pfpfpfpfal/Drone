"""APF: притяжение к подцели + отталкивание от препятствий и соседей (с тангенциальной добавкой)."""

from __future__ import annotations

import numpy as np

from ...core.types import AgentState, Vec3
from .base import Neighbor, SubgoalNavigator


class APFNavigator(SubgoalNavigator):
    LOOK = 0.8  # с, упреждение по относительной скорости

    def command(self, i: int, drone: AgentState, aim: Vec3, neighbors: list[Neighbor], t: float) -> Vec3:
        v = self.preferred(i, drone, aim, t)
        nc = self.nc
        push = np.zeros(3)
        for nb in neighbors:
            rel_now = drone.pos - nb.pos
            rel_now[2] = 0.0
            # расстояние с упреждением: где окажемся относительно соседа через `look` секунд
            rel_fut = rel_now + (drone.vel - nb.vel) * self.LOOK
            rel_fut[2] = 0.0
            d_now, d_fut = float(np.linalg.norm(rel_now)), float(np.linalg.norm(rel_fut))
            d = min(d_now, d_fut)
            if d >= nc.neighbor_range or d_now < 1e-6:
                continue
            ref = rel_fut if d_fut < d_now and d_fut > 1e-6 else rel_now
            away = ref / float(np.linalg.norm(ref))
            w = (1.0 - d / nc.neighbor_range) ** 2 * 2.5
            swirl = np.array([-away[1], away[0], 0.0])
            push += w * (away + nc.swirl * swirl)
        v = v + nc.neighbor_gain * push * self.v_max * 0.5
        h = float(np.hypot(v[0], v[1]))
        if h > self.v_max:
            v[:2] *= self.v_max / h
        return self.make_safe(drone, v)
