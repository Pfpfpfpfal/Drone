"""Мир: границы, препятствия, цели G1..GK, старт X и стартовые позиции роя."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..core.geometry import Box, Cylinder, Obstacle, ObstacleSet
from ..core.types import Goal


@dataclass
class World:
    size: np.ndarray  # (3,) границы: [0, size]
    obstacles: list[Obstacle]
    goals: list[Goal]
    goal_true: int  # индекс настоящей цели X (рой его не знает)
    evader_start: np.ndarray  # (3,)
    pursuer_starts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    flight_z: float = 10.0
    seed: int | None = None

    @cached_property
    def obstacle_set(self) -> ObstacleSet:
        return ObstacleSet(self.obstacles)

    @property
    def true_goal(self) -> Goal:
        return self.goals[self.goal_true]

    @property
    def n_goals(self) -> int:
        return len(self.goals)

    def in_bounds(self, p, margin: float = 0.0) -> bool:
        p = np.asarray(p)
        return bool(np.all(p >= margin) and np.all(p <= self.size - margin))

    def clearance(self, p) -> float:
        """Знаковое расстояние до ближайшего препятствия (inf, если препятствий нет)."""
        return self.obstacle_set.distance(p)

    def collides(self, p, radius: float) -> bool:
        return self.clearance(p) < radius or not self.in_bounds(p, radius)

    def raycast(self, origin, dirs, max_dist: float = np.inf) -> np.ndarray:
        """Дальномер: расстояние до препятствия или границы мира по каждому лучу."""
        o = np.asarray(origin, float)
        D = np.atleast_2d(np.asarray(dirs, float))
        t = self.obstacle_set.raycast(o, D, max_dist)
        with np.errstate(divide="ignore", invalid="ignore"):
            tb = np.where(D > 1e-12, (self.size - o) / D, np.where(D < -1e-12, -o / D, np.inf))
        t = np.minimum(t, tb.min(axis=1))
        return np.where(t <= max_dist, t, np.inf)

    def density(self) -> float:
        """Доля площади карты (вид сверху), занятая препятствиями."""
        return sum(o.footprint_area for o in self.obstacles) / float(self.size[0] * self.size[1])

    # ---------- сериализация (датасеты, экспорт в Gazebo) ----------
    def to_dict(self) -> dict:
        obs = []
        for o in self.obstacles:
            if isinstance(o, Cylinder):
                obs.append(
                    {"type": "cylinder", "center": o.center.tolist(), "radius": o.radius, "height": o.height}
                )
            else:
                obs.append(
                    {
                        "type": "box",
                        "center": o.center.tolist(),
                        "size": np.asarray(o.size).tolist(),
                        "yaw": o.yaw,
                    }
                )
        return {
            "size": self.size.tolist(),
            "obstacles": obs,
            "goals": [{"pos": g.pos.tolist(), "radius": g.radius} for g in self.goals],
            "goal_true": self.goal_true,
            "evader_start": self.evader_start.tolist(),
            "pursuer_starts": self.pursuer_starts.tolist(),
            "flight_z": self.flight_z,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> World:
        obs: list[Obstacle] = []
        for o in d["obstacles"]:
            if o["type"] == "cylinder":
                obs.append(Cylinder(np.array(o["center"]), o["radius"], o["height"]))
            else:
                obs.append(Box(np.array(o["center"]), np.array(o["size"]), o["yaw"]))
        return cls(
            size=np.array(d["size"], float),
            obstacles=obs,
            goals=[Goal(np.array(g["pos"], float), g["radius"]) for g in d["goals"]],
            goal_true=d["goal_true"],
            evader_start=np.array(d["evader_start"], float),
            pursuer_starts=np.array(d["pursuer_starts"], float).reshape(-1, 3),
            flight_z=d["flight_z"],
            seed=d.get("seed"),
        )
