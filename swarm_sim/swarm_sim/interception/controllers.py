"""Простые контроллеры игры (этап 1).

Контроллер получает своё состояние и полный снимок игры GameState и
возвращает желаемую скорость:

    compute_velocity(agent, state) -> np.ndarray

Это минимальные контроллеры для работоспособной игры, а не стратегии:
    direct_to_goal  — нарушитель летит прямо к защищаемой цели;
    direct_pursuit  — перехватчик летит прямо на текущую позицию нарушителя.

Обход препятствий — существующие потенциальные поля (PotentialFields),
расхождение перехватчиков между собой — существующий CollisionAvoidance.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Protocol, Sequence, cast

import numpy as np

from ..collision_avoidance import CollisionAvoidance
from ..drone import Drone
from ..obstacle import Obstacle
from ..potential_fields import PotentialFields
from ..utils import limit_speed, safe_normalize
from .state import INTERCEPTOR, INTRUDER, AgentState, GameState


class Controller(Protocol):
    """Интерфейс контроллера участника игры."""

    def compute_velocity(self, agent: AgentState, state: GameState) -> np.ndarray:
        ...


class _ObstacleNavigator:
    """Полёт к точке на максимальной скорости с обходом препятствий (APF).

    Притяжение — единичный вектор на цель, умноженный на max_velocity
    («летит прямо»), и подавленный у препятствий, как в Swarm. Сторона обхода
    выбирается по ближайшему препятствию в сторону цели.
    """

    def __init__(self, k_obstacle: float = 1.5, sensor_range: float = 5.0) -> None:
        self.potential_fields = PotentialFields(k_obstacle=k_obstacle, sensor_range=sensor_range)

    def navigate(
        self, agent: AgentState, target: np.ndarray, obstacles: Sequence[Obstacle]
    ) -> np.ndarray:
        pos = np.array(agent.position, dtype=float)
        target = np.asarray(target, dtype=float)
        pf = self.potential_fields
        obstacles = list(obstacles)

        to_target = target - pos
        to_target[2] = 0.0  # игра в плоскости: высота фиксирована
        v = agent.max_velocity * safe_normalize(to_target)
        v *= pf.attraction_scale(pos, obstacles, target)

        if obstacles:
            nearest = min(obstacles, key=lambda o: o.distance_from([pos[0], pos[1], o.center[2]]))
            side = pf.detour_side(pos, target, nearest.center)
            for obs in obstacles:
                v += pf.repulsion_from_obstacle(
                    pos, obs.center, obs.radius, obs.influence_radius, target, side=side
                )
        return limit_speed(v, agent.max_velocity)


class DirectToGoal:
    """Нарушитель: прямо к защищаемой цели."""

    def __init__(self, k_obstacle: float = 1.5, sensor_range: float = 5.0) -> None:
        self.navigator = _ObstacleNavigator(k_obstacle, sensor_range)

    def compute_velocity(self, agent: AgentState, state: GameState) -> np.ndarray:
        return self.navigator.navigate(agent, state.goal, state.obstacles)


class DirectPursuit:
    """Перехватчик: прямо на текущую позицию нарушителя.

    Перехватчики расходятся между собой через CollisionAvoidance;
    с нарушителем отталкивания нет — сближение с ним и есть цель.
    """

    def __init__(
        self,
        k_obstacle: float = 1.5,
        sensor_range: float = 5.0,
        safe_distance: float = 1.0,
        k_avoidance: float = 1.2,
    ) -> None:
        self.navigator = _ObstacleNavigator(k_obstacle, sensor_range)
        self.collision_avoidance = CollisionAvoidance(
            safe_distance=safe_distance, k_avoidance=k_avoidance
        )

    def compute_velocity(self, agent: AgentState, state: GameState) -> np.ndarray:
        v = self.navigator.navigate(agent, state.intruder.position, state.obstacles)
        # CollisionAvoidance использует только id и position, которые есть
        # и у AgentState, поэтому снимки передаются вместо дронов
        me = cast(Drone, agent)
        teammates = cast(List[Drone], [a for a in state.interceptors if a.id != agent.id])
        ca = self.collision_avoidance
        v = limit_speed(v + ca.avoidance_force(me, teammates), agent.max_velocity)
        return ca.filter_velocity(me, v, teammates)


# имя в YAML -> (фабрика, допустимая роль)
CONTROLLERS: Dict[str, tuple[Callable[..., Controller], str]] = {
    "direct_to_goal": (DirectToGoal, INTRUDER),
    "direct_pursuit": (DirectPursuit, INTERCEPTOR),
}


def make_controller(name: str, **params) -> Controller:
    """Создание контроллера по имени из конфига."""
    if name not in CONTROLLERS:
        raise ValueError(f"неизвестный контроллер «{name}»; доступны: {sorted(CONTROLLERS)}")
    factory, _role = CONTROLLERS[name]
    return factory(**params)
