"""Препятствия, расстояния, пересечения отрезков, ray-cast (в т.ч. для лидара).

Все формы заданы геометрическим центром. Вертикальная ось — z.
Векторизованный набор `ObstacleSet` считает сразу по всем препятствиям.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

INF = np.inf


@dataclass(frozen=True)
class Cylinder:
    center: np.ndarray  # (3,) геометрический центр
    radius: float
    height: float  # полная высота

    def inflated(self, m: float) -> Cylinder:
        return Cylinder(self.center, self.radius + m, self.height + 2 * m)

    @property
    def footprint_area(self) -> float:
        return float(np.pi * self.radius**2)

    @property
    def bounding_radius_xy(self) -> float:
        return float(self.radius)


@dataclass(frozen=True)
class Box:
    center: np.ndarray  # (3,)
    size: np.ndarray  # (3,) полные размеры вдоль локальных осей x, y, z
    yaw: float = 0.0  # поворот вокруг z, рад

    def inflated(self, m: float) -> Box:
        return Box(self.center, np.asarray(self.size) + 2 * m, self.yaw)

    @property
    def footprint_area(self) -> float:
        return float(self.size[0] * self.size[1])

    @property
    def bounding_radius_xy(self) -> float:
        return float(np.hypot(self.size[0], self.size[1]) / 2)


Obstacle = Cylinder | Box


def _slab(o, d, h):
    """Интервал t, при котором |o + t d| <= h (по одной оси, с учётом d == 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (-h - o) * inv
        t2 = (h - o) * inv
    tn = np.minimum(t1, t2)
    tf = np.maximum(t1, t2)
    par = np.abs(d) < 1e-12
    inside = np.abs(o) <= h
    tn = np.where(par, np.where(inside, -INF, INF), tn)
    tf = np.where(par, np.where(inside, INF, -INF), tf)
    return tn, tf


def _rot(v, yaw):
    """Повернуть (..., 3) на угол yaw вокруг z; yaw — массив, бродкастится по оси перед 3."""
    c, s = np.cos(yaw), np.sin(yaw)
    x = v[..., 0] * c - v[..., 1] * s
    y = v[..., 0] * s + v[..., 1] * c
    return np.stack([x, y, np.broadcast_to(v[..., 2], x.shape)], axis=-1)


class ObstacleSet:
    """Набор препятствий в виде массивов — быстрые запросы по всем сразу."""

    def __init__(self, obstacles: list[Obstacle]):
        self.obstacles = list(obstacles)
        cyl = [o for o in obstacles if isinstance(o, Cylinder)]
        box = [o for o in obstacles if isinstance(o, Box)]
        self.c_center = np.array([c.center for c in cyl], float).reshape(-1, 3)
        self.c_r = np.array([c.radius for c in cyl], float)
        self.c_hh = np.array([c.height / 2 for c in cyl], float)
        self.b_center = np.array([b.center for b in box], float).reshape(-1, 3)
        self.b_half = np.array([np.asarray(b.size) / 2 for b in box], float).reshape(-1, 3)
        self.b_yaw = np.array([b.yaw for b in box], float)

    def __len__(self) -> int:
        return len(self.obstacles)

    def inflated(self, m: float) -> ObstacleSet:
        return ObstacleSet([o.inflated(m) for o in self.obstacles])

    # ---------- расстояния ----------
    def sdf(self, points: np.ndarray) -> np.ndarray:
        """Знаковое расстояние от точек (m, 3) до ближайшего препятствия (<0 внутри).
        Для пустого набора — +inf."""
        pts = np.atleast_2d(np.asarray(points, float))
        out = np.full(len(pts), INF)
        if len(self.c_r):
            p = pts[:, None, :] - self.c_center[None]
            dxy = np.hypot(p[..., 0], p[..., 1]) - self.c_r
            dz = np.abs(p[..., 2]) - self.c_hh
            d = np.hypot(np.maximum(dxy, 0), np.maximum(dz, 0)) + np.minimum(np.maximum(dxy, dz), 0)
            out = np.minimum(out, d.min(axis=1))
        if len(self.b_yaw):
            p = _rot(pts[:, None, :] - self.b_center[None], -self.b_yaw[None])
            q = np.abs(p) - self.b_half[None]
            d = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0)
            out = np.minimum(out, d.min(axis=1))
        return out

    def distance(self, point) -> float:
        return float(self.sdf(np.asarray(point, float)[None])[0])

    # ---------- лучи ----------
    def raycast(self, origin, dirs, max_dist: float = INF) -> np.ndarray:
        """Расстояние вдоль каждого луча до первого препятствия (inf — нет попадания).

        origin: (3,), dirs: (n, 3) единичные векторы. Если origin внутри препятствия — 0.
        """
        o = np.asarray(origin, float)
        D = np.atleast_2d(np.asarray(dirs, float))
        n = len(D)
        best = np.full(n, INF)
        if len(self.c_r):
            lo = o[None] - self.c_center  # (m,3)
            d = D[:, None, :]  # (n,1,3)
            a = d[..., 0] ** 2 + d[..., 1] ** 2
            b = lo[None, :, 0] * d[..., 0] + lo[None, :, 1] * d[..., 1]
            c = (lo[:, 0] ** 2 + lo[:, 1] ** 2 - self.c_r**2)[None]
            with np.errstate(divide="ignore", invalid="ignore"):
                disc = b * b - a * c
                sq = np.sqrt(np.maximum(disc, 0))
                t1 = (-b - sq) / a
                t2 = (-b + sq) / a
            par = a < 1e-12
            tn = np.where(par, np.where(c <= 0, -INF, INF), np.where(disc < 0, INF, t1))
            tf = np.where(par, np.where(c <= 0, INF, -INF), np.where(disc < 0, -INF, t2))
            zn, zf = _slab(lo[None, :, 2], d[..., 2], self.c_hh[None])
            best = np.minimum(best, self._first_hit(np.maximum(tn, zn), np.minimum(tf, zf)))
        if len(self.b_yaw):
            lo = _rot(o[None] - self.b_center, -self.b_yaw)  # (m,3)
            ld = _rot(D[:, None, :], -self.b_yaw[None])  # (n,m,3)
            tn = np.full((n, len(self.b_yaw)), -INF)
            tf = np.full((n, len(self.b_yaw)), INF)
            for ax in range(3):
                an, af = _slab(lo[None, :, ax], ld[..., ax], self.b_half[None, :, ax])
                tn = np.maximum(tn, an)
                tf = np.minimum(tf, af)
            best = np.minimum(best, self._first_hit(tn, tf))
        best = np.where(best <= max_dist, best, INF)
        return best

    @staticmethod
    def _first_hit(tn, tf):
        hit = (tn <= tf) & (tf >= 0)
        t = np.where(hit, np.maximum(tn, 0.0), INF)
        return t.min(axis=1)

    def segment_hit(self, a, b, margin: float = 0.0) -> float | None:
        """Доля пути s∈[0,1] отрезка a→b до первого касания препятствий (с запасом margin)."""
        a = np.asarray(a, float)
        d = np.asarray(b, float) - a
        length = float(np.linalg.norm(d))
        s = self.inflated(margin) if margin else self
        if length < 1e-12:
            return 0.0 if s.distance(a) <= 0 else None
        t = s.raycast(a, (d / length)[None], length)[0]
        return None if not np.isfinite(t) else float(t / length)

    def segment_intersects(self, a, b, margin: float = 0.0) -> bool:
        return self.segment_hit(a, b, margin) is not None


# ---------- удобные методы для одиночных форм ----------
def sdf(obstacle: Obstacle, point) -> float:
    return ObstacleSet([obstacle]).distance(point)


def raycast(obstacle: Obstacle, origin, dirs, max_dist: float = INF) -> np.ndarray:
    return ObstacleSet([obstacle]).raycast(origin, dirs, max_dist)


def segment_intersects(obstacle: Obstacle, a, b, margin: float = 0.0) -> bool:
    return ObstacleSet([obstacle]).segment_intersects(a, b, margin)


def first_time_within(rel0: np.ndarray, rel1: np.ndarray, r: float) -> float | None:
    """Наименьшее s∈[0,1], при котором |rel0 + s (rel1 - rel0)| <= r (линейное движение)."""
    b = rel1 - rel0
    A = float(b @ b)
    C = float(rel0 @ rel0) - r * r
    if C <= 0:
        return 0.0
    if A < 1e-12:
        return None
    B = 2 * float(rel0 @ b)
    disc = B * B - 4 * A * C
    if disc < 0:
        return None
    s = (-B - np.sqrt(disc)) / (2 * A)
    return float(s) if 0.0 <= s <= 1.0 else None


def box_exit_fraction(a, b, lo, hi) -> float | None:
    """Доля s∈[0,1], при которой отрезок a→b покидает параллелепипед [lo, hi]; None — не покидает.
    Если a уже снаружи — 0."""
    a = np.asarray(a, float)
    d = np.asarray(b, float) - a
    if np.any(a < lo) or np.any(a > hi):
        return 0.0
    tf = INF
    for ax in range(3):
        if abs(d[ax]) < 1e-12:
            continue
        t = ((hi[ax] if d[ax] > 0 else lo[ax]) - a[ax]) / d[ax]
        tf = min(tf, t)
    return float(tf) if tf < 1.0 else None
