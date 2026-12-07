"""Б1. Прямой нарушитель X: путь A* к настоящей цели и следование по нему."""

from __future__ import annotations

import numpy as np

from .base import PathPolicy


class DirectEvader(PathPolicy):
    def build_path(self) -> np.ndarray:
        start = self.world.evader_start[:2]
        grid = self.grid_for(start, [self.goal[:2]])
        return grid.plan(start, self.goal[:2], smooth=True)
