"""Избегание столкновений между дронами (отталкивание от соседей).

Если расстояние между дронами меньше safe_distance — добавляется
отталкивающий вектор.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .drone import Drone
from .utils import safe_normalize


class CollisionAvoidance:
    """Отталкивание соседних дронов друг от друга.

    Атрибуты:
        safe_distance: минимально допустимое расстояние между дронами.
        k_avoidance: коэффициент силы отталкивания.
        influence: радиус, в пределах которого включается отталкивание
            (обычно несколько больше safe_distance).
    """

    def __init__(
        self,
        safe_distance: float = 1.5,
        k_avoidance: float = 1.2,
        influence: float | None = None,
    ) -> None:
        self.safe_distance = float(safe_distance)
        self.k_avoidance = float(k_avoidance)
        self.influence = float(influence) if influence else self.safe_distance * 2.0
        # радиус фильтра безопасности (см. filter_velocity): с запасом к
        # safe_distance, т.к. за шаг dt дроны успевают сблизиться
        self.filter_distance = self.safe_distance * 1.25

    def avoidance_force(
        self,
        drone: Drone,
        others: Sequence[Drone],
        influence: float | None = None,
    ) -> np.ndarray:
        """Суммарный отталкивающий вектор от всех соседей.

        influence — радиус включения отталкивания вместо self.influence
        (например, только опасная зона safe_distance для лидера).
        """
        influence = self.influence if influence is None else float(influence)
        force = np.zeros(3)
        for other in others:
            if other.id == drone.id:
                continue
            delta = drone.position - other.position
            dist = float(np.linalg.norm(delta))
            if dist < 1e-9:
                # дроны совпали — отталкиваем в случайном направлении по оси x
                delta = np.array([1.0, 0.0, 0.0])
                dist = 1e-9

            if dist >= influence:
                continue

            # сила максимальна при dist <= safe_distance и спадает к influence
            penetration = max(influence - dist, 0.0)
            strength = self.k_avoidance * penetration / influence
            force += strength * safe_normalize(delta)
        return force

    def filter_velocity(
        self, drone: Drone, velocity: np.ndarray, others: Sequence[Drone]
    ) -> np.ndarray:
        """Фильтр безопасности: запрет сближения внутри filter_distance.

        Отталкивание — «мягкая» сила, и рядом с препятствием её может
        пересилить обход препятствия (дрон протискивается вдоль поверхности
        прямо через соседа). Поэтому для каждого соседа ближе filter_distance
        из скорости убирается составляющая, направленная к нему: внутри
        опасной зоны дроны могут только расходиться.

        При нескольких соседях поправка для одного может вернуть движение
        к другому, поэтому проекции повторяются, пока ограничения не выполнены
        для всех (нулевая скорость подходит всегда, так что процесс сходится).
        """
        v = np.asarray(velocity, dtype=float).copy()
        dirs = []
        for other in others:
            if other.id == drone.id:
                continue
            delta = other.position - drone.position
            dist = float(np.linalg.norm(delta))
            if dist < self.filter_distance and dist >= 1e-9:
                dirs.append(delta / dist)  # направление на соседа
        for _ in range(20):
            violated = False
            for u in dirs:
                towards = float(np.dot(v, u))
                if towards > 1e-9:
                    v -= towards * u
                    violated = True
            if not violated:
                break
        return v

    def min_distance(self, drones: Sequence[Drone]) -> float:
        """Минимальное попарное расстояние между всеми дронами."""
        if len(drones) < 2:
            return float("inf")
        min_d = float("inf")
        for i, a in enumerate(drones):
            for b in drones[i + 1:]:
                d = float(np.linalg.norm(a.position - b.position))
                if d < min_d:
                    min_d = d
        return min_d

    def collisions_exist(self, drones: Sequence[Drone]) -> bool:
        """Нарушено ли безопасное расстояние хотя бы для одной пары."""
        for i, a in enumerate(drones):
            for b in drones[i + 1:]:
                if float(np.linalg.norm(a.position - b.position)) < self.safe_distance:
                    return True
        return False