"""Ломаная: длина дуги, проекция точки, точка по длине дуги."""

from __future__ import annotations

import numpy as np


class Polyline:
    def __init__(self, pts: np.ndarray):
        self.pts = np.asarray(pts, float)
        if len(self.pts) < 2:
            self.pts = np.vstack([self.pts, self.pts])
        self.seg = np.diff(self.pts, axis=0)
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])

    def project(self, p) -> float:
        """Длина дуги ближайшей к p точки ломаной."""
        p = np.asarray(p, float)
        d2 = np.maximum((self.seg**2).sum(axis=1), 1e-12)
        u = np.clip(((p - self.pts[:-1]) * self.seg).sum(axis=1) / d2, 0, 1)
        foot = self.pts[:-1] + u[:, None] * self.seg
        i = int(np.argmin(((foot - p) ** 2).sum(axis=1)))
        return float(self.cum[i] + u[i] * self.seg_len[i])

    def sample(self, s) -> np.ndarray:
        """Точки по длинам дуги s (массив), с насыщением на концах."""
        s = np.clip(np.asarray(s, float), 0, self.length)
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg) - 1)
        u = np.where(self.seg_len[i] > 1e-12, (s - self.cum[i]) / np.maximum(self.seg_len[i], 1e-12), 0.0)
        return self.pts[i] + u[:, None] * self.seg[i]

    def point_at(self, s: float) -> np.ndarray:
        return self.sample(np.array([s]))[0]
