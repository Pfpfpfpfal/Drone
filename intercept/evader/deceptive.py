"""Б2. Хитрый X: сначала к ложной цели G_f, в точке разворота — к настоящей G."""

from __future__ import annotations

import numpy as np

from .base import PathPolicy


class DeceptiveEvader(PathPolicy):
    def pick_fake_goal(self) -> int | None:
        others = [k for k in range(self.world.n_goals) if k != self.goal_index]
        if not others:
            return None
        k = self.ecfg.deceptive.fake_goal
        return k if k in others else int(self.rng.choice(others))

    def build_path(self) -> np.ndarray:
        start = self.world.evader_start[:2]
        goal = self.goal[:2]
        fake = self.pick_fake_goal()
        self.fake_goal_index = fake
        if fake is None:  # единственная цель — обманывать некого
            return self.grid_for(start, [goal]).plan(start, goal, smooth=True)
        gf = self.world.goals[fake].pos[:2]
        grid = self.grid_for(start, [goal, gf])
        raw = grid.plan(start, gf, smooth=False)  # путь к ложной цели по клеткам
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))])

        dc = self.ecfg.deceptive
        if dc.mode == "fraction":
            idx = int(np.searchsorted(cum, dc.turn_fraction * cum[-1]))
        else:
            # самая дальняя точка на пути к G_f, куда ещё можно свернуть, не превысив бюджет крюка:
            # лишняя стоимость = путь до точки + стоимость от неё до G - стоимость от старта до G
            d0 = grid.cost_to_go(goal, start)
            extra = np.array([cum[i] + grid.cost_to_go(goal, raw[i]) - d0 for i in range(len(raw))])
            bad = np.nonzero(extra > dc.detour_budget * d0)[0]
            idx = (int(bad[0]) - 1) if len(bad) else len(raw) - 1
        idx = int(np.clip(idx, 1, len(raw) - 1))
        self.turn_point = raw[idx].copy()

        leg1 = grid.smooth(raw[: idx + 1])
        leg2 = grid.plan(self.turn_point, goal, smooth=True)
        return np.vstack([leg1, leg2[1:]])
