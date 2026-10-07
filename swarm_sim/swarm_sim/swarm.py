"""Совокупность дронов: leader-follower, формация, избегание столкновений."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .drone import Drone
from .obstacle import Obstacle
from .formation_controller import FormationController
from .collision_avoidance import CollisionAvoidance
from .potential_fields import PotentialFields
from .utils import limit_speed


class Swarm:
    """Управляемый рой дронов.

    Суммарный управляющий вектор скорости для каждого дрона:
        v = k_goal     * направление_к_цели
          + k_formation* возврат_к_формации     (для ведомых)
          + k_avoidance* отталкивание_от_соседей
          + APF          обход_препятствий
    затем ограничивается по max_velocity.
    """

    def __init__(
        self,
        goal_position: Sequence[float],
        k_goal: float = 0.8,
        k_formation: float = 0.6,
        k_avoidance: float = 1.2,
        max_velocity: float = 2.0,
        safe_distance: float = 1.5,
        sensor_range: float = 5.0,
    ) -> None:
        self.goal_position = np.asarray(goal_position, dtype=float)
        self.k_goal = float(k_goal)
        self.max_velocity = float(max_velocity)

        self.drones: List[Drone] = []
        self.obstacles: List[Obstacle] = []
        self.leader: Optional[Drone] = None

        self.formation_controller = FormationController(k_formation=k_formation)
        self.collision_avoidance = CollisionAvoidance(
            safe_distance=safe_distance, k_avoidance=k_avoidance
        )
        self.potential_fields = PotentialFields(
            k_goal=k_goal, k_obstacle=1.5, sensor_range=sensor_range
        )
        # зазор между поверхностью препятствия и точкой формации,
        # вытолкнутой из препятствия (см. formation_target)
        self.slot_clearance = 0.5
        # сторона обхода препятствий, выбранная лидером при входе в их зону
        # (см. _update_detour_side); id дрона -> +1/-1
        self._detour_side: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # Настройка роя
    # ------------------------------------------------------------------
    def add_drone(
        self,
        drone: Drone,
        offset: Optional[Sequence[float]] = None,
        set_goal: bool = True,
    ) -> Drone:
        """Добавление дрона. Первый добавленный становится лидером."""
        self.drones.append(drone)
        if offset is not None:
            drone.set_formation_offset(offset)

        if self.leader is None:
            self.leader = drone
            drone.is_leader = True
        if set_goal:
            drone.set_target(self.goal_position)
        return drone

    def add_obstacle(self, obstacle: Obstacle) -> None:
        """Добавление препятствия."""
        self.obstacles.append(obstacle)

    # ------------------------------------------------------------------
    # Управление
    # ------------------------------------------------------------------
    def formation_target(self, drone: Drone) -> np.ndarray:
        """Достижимая точка формации ведомого.

        Обычно это leader.position + offset. Если эта точка попала внутрь
        препятствия (например, цель роя у края препятствия), она выталкивается
        на ближайшую свободную точку — поверхность + slot_clearance, иначе
        ведомый бесконечно пытался бы влететь в препятствие.

        Выталкивание повторяется, пока точка не окажется вне всех препятствий:
        у перекрывающихся препятствий выход из одного может попасть в другое.
        """
        assert self.leader is not None
        target = (self.leader.position + drone.formation_offset).copy()
        for _ in range(10):
            moved = False
            for obs in self.obstacles:
                delta = target[:2] - obs.center[:2]
                dist = float(np.linalg.norm(delta))
                need = obs.radius + self.slot_clearance
                if dist >= need:
                    continue
                if dist < 1e-9:
                    # точка ровно в центре — выталкиваем в сторону лидера
                    delta = self.leader.position[:2] - obs.center[:2]
                    dist = float(np.linalg.norm(delta))
                    if dist < 1e-9:
                        delta, dist = np.array([1.0, 0.0]), 1.0
                target[:2] = obs.center[:2] + delta / dist * need
                moved = True
            if not moved:
                break
        return target

    def drone_target(self, drone: Drone) -> np.ndarray:
        """Текущая цель дрона: цель миссии для лидера, точка формации для ведомого."""
        assert self.leader is not None
        if drone.id == self.leader.id:
            return (
                drone.target_position
                if drone.target_position is not None
                else self.goal_position
            )
        return self.formation_target(drone)

    def desired_velocity(self, drone: Drone) -> np.ndarray:
        """Управляющая скорость одного дрона.

        Лидер летит к цели. Ведомые следуют за лидером, удерживая свою точку
        формации (leader.position + offset), — классический leader-follower.
        """
        assert self.leader is not None, "Рой не инициализирован (нет лидера)"

        # 1) стремление к цели:
        #    лидер -> абсолютная цель; ведомый -> точка формации за лидером
        target = self.drone_target(drone)

        v_goal = self.potential_fields.attraction(drone.position, target)
        # насыщаем притяжение, чтобы оно не заглушало отталкивание от препятствий
        v_goal = limit_speed(v_goal, self.max_velocity)
        # подавляем притяжение в зоне влияния препятствий (обход по дуге)
        v_goal *= self.potential_fields.attraction_scale(
            drone.position, self.obstacles, target
        )

        # 2) возврат к формации (для ведомых) — усиливает удержание формации;
        #    как и притяжение, подавляется у препятствий, иначе тянет внутрь
        v_formation = self.formation_controller.formation_correction(
            drone, self.leader, desired=target
        ) * self.potential_fields.attraction_scale(drone.position, self.obstacles, target)

        # 3) отталкивание от соседей. Лидер имеет приоритет: дистанцию держат
        #    ведомые, а лидер уворачивается только в опасной зоне safe_distance,
        #    иначе ведомые у цели «выталкивают» его и он не может её достичь
        if drone.id == self.leader.id:
            v_avoidance = self.collision_avoidance.avoidance_force(
                drone, self.drones,
                influence=self.collision_avoidance.safe_distance,
            )
        else:
            v_avoidance = self.collision_avoidance.avoidance_force(drone, self.drones)

        # 4) обход препятствий (только repulsion-часть APF). Сторона обхода
        #    одна на все препятствия: у лидера — зафиксированная при входе в их
        #    зону, у ведомых — к цели по ближайшему препятствию (их цель —
        #    точка формации — всё время движется вместе с лидером)
        v_obstacle = np.zeros(3)
        side = self._detour_side.get(drone.id)
        if side is None and self.obstacles:
            nearest = min(self.obstacles, key=lambda o: o.distance_from(
                [drone.x, drone.y, o.center[2]]))
            side = self.potential_fields.detour_side(drone.position, target, nearest.center)
        for obs in self.obstacles:
            v_obstacle += self.potential_fields.repulsion_from_obstacle(
                drone.position, obs.center, obs.radius, obs.influence_radius,
                target, side=side,
            )

        v = v_goal + v_formation + v_avoidance + v_obstacle
        return v

    def compute_commands(self) -> None:
        """Расчёт управляющих скоростей всех дронов.

        После ограничения по max_velocity применяется фильтр безопасности:
        внутри опасной зоны дроны не могут сближаться (см.
        CollisionAvoidance.filter_velocity).
        """
        for drone in self.drones:
            self._update_detour_side(drone)
            v = limit_speed(self.desired_velocity(drone), self.max_velocity)
            drone.velocity = self.collision_avoidance.filter_velocity(
                drone, v, self.drones
            )

    def _update_detour_side(self, drone: Drone) -> None:
        """Выбор стороны обхода препятствий лидером — один раз на вход в их зону.

        Сторона выбирается в сторону цели при входе в зону влияния и держится,
        пока лидер не выйдет из зон всех препятствий. Если пересчитывать её на
        каждом шаге, у группы препятствий она переключается и загоняет лидера
        в щель между ними; при одной стороне группа огибается целиком, как
        одно тело. Ведомые сторону не фиксируют (см. desired_velocity).
        """
        near = [
            o for o in self.obstacles
            if o.distance_from([drone.x, drone.y, o.center[2]]) < o.influence_radius
        ]
        if not near or drone.id != self.leader.id:
            self._detour_side.pop(drone.id, None)
        elif drone.id not in self._detour_side:
            nearest = min(near, key=lambda o: o.distance_from([drone.x, drone.y, o.center[2]]))
            self._detour_side[drone.id] = self.potential_fields.detour_side(
                drone.position, self.drone_target(drone), nearest.center
            )

    def step(self, dt: float) -> None:
        """Один шаг симуляции: расчёт команд и интегрирование движения."""
        self.compute_commands()
        for drone in self.drones:
            drone.step(dt)

    # ------------------------------------------------------------------
    # Метрики
    # ------------------------------------------------------------------
    def formation_error(self) -> float:
        """Средняя ошибка формации по всем ведомым."""
        if self.leader is None:
            return 0.0
        return self.formation_controller.swarm_formation_error(
            self.drones, self.leader
        )

    def reachable_formation_error(self) -> float:
        """Средняя ошибка формации относительно достижимых точек формации.

        В отличие от formation_error(), учитывает, что точка формации внутри
        препятствия недостижима (см. formation_target).
        """
        if self.leader is None:
            return 0.0
        followers = [d for d in self.drones if d.id != self.leader.id]
        if not followers:
            return 0.0
        return sum(
            float(np.linalg.norm(self.formation_target(d) - d.position))
            for d in followers
        ) / len(followers)

    def min_distance(self) -> float:
        """Минимальное расстояние между дронами."""
        return self.collision_avoidance.min_distance(self.drones)

    def all_reached_goal(self, formation_threshold: float = 0.6) -> bool:
        """Достигнута ли цель миссии.

        Миссия считается выполненной, когда лидер достиг целевой точки,
        а ошибка формации всех ведомых мала (рой собрался у цели). Точки
        формации, попавшие в препятствие, заменяются достижимыми.
        """
        if self.leader is None:
            return False
        return (
            self.leader.has_reached_goal()
            and self.reachable_formation_error() <= formation_threshold
        )