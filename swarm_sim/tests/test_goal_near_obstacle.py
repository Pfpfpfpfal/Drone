"""Тест 5: цель у края препятствия достижима.

Регрессия: если цель лежала в зоне влияния препятствия, лидер зависал там, где
притяжение уравновешено отталкиванием, а ведомые бесконечно пытались выстроиться
в формацию (их точки формации попадали внутрь препятствия).
"""

from __future__ import annotations

import numpy as np
import pytest

from swarm_sim.drone import Drone
from swarm_sim.obstacle import Obstacle
from swarm_sim.simulation import build_swarm_from_config
from swarm_sim.swarm import Swarm
from swarm_sim.utils import load_config

CENTER = np.array([10.0, 5.0])
RADIUS = 2.0


def _goal_near_obstacle(clearance: float, angle_deg: float) -> list:
    a = np.radians(angle_deg)
    g = CENTER + (RADIUS + clearance) * np.array([np.cos(a), np.sin(a)])
    return [float(g[0]), float(g[1]), 2.0]


def _run(swarm: Swarm, max_time: float = 120.0, dt: float = 0.1):
    """Прогон до достижения цели; возвращает (время, мин. зазор до препятствий,
    мин. дистанцию между дронами)."""
    t, clearance, pair = 0.0, float("inf"), float("inf")
    while t < max_time and not swarm.all_reached_goal():
        swarm.step(dt)
        t += dt
        pair = min(pair, swarm.min_distance())
        for d in swarm.drones:
            for o in swarm.obstacles:
                clearance = min(clearance, o.distance_from([d.x, d.y, o.center[2]]))
    return t, clearance, pair


@pytest.mark.parametrize("clearance", [0.15, 0.5, 1.0, 2.0, 3.5])
@pytest.mark.parametrize("angle", [0, 90, 180, 270, 330])
def test_swarm_reaches_goal_near_obstacle(scenario02_config_path, clearance, angle):
    config = load_config(str(scenario02_config_path))
    config["leader"]["goal_position"] = _goal_near_obstacle(clearance, angle)
    swarm = build_swarm_from_config(config)

    _, min_clearance, min_pair = _run(swarm)

    assert swarm.all_reached_goal(), (
        f"рой не достиг цели: лидер в {swarm.leader.distance_to_goal():.2f} м, "
        f"ошибка формации {swarm.reachable_formation_error():.2f} м"
    )
    assert min_clearance > 0.0, "дрон залетел в препятствие"
    assert min_pair >= swarm.collision_avoidance.safe_distance


def test_single_drone_reaches_goal_inside_influence_zone():
    swarm = Swarm(goal_position=[12.5, 5.0, 2.0], sensor_range=6.0)
    leader = Drone(1, 0.0, 5.0, 2.0, is_leader=True)
    swarm.add_drone(leader, offset=[0.0, 0.0, 0.0])
    swarm.add_obstacle(Obstacle(center=[10.0, 5.0, 0.0], radius=2.0, influence_radius=4.0))

    _, min_clearance, _ = _run(swarm)

    assert leader.has_reached_goal()
    assert min_clearance > 0.0


def test_formation_target_pushed_out_of_obstacle():
    swarm = Swarm(goal_position=[0.0, 0.0, 0.0])
    leader = Drone(1, 0.0, 0.0, 0.0, is_leader=True)
    follower = Drone(2, -3.0, 0.0, 0.0)
    swarm.add_drone(leader, offset=[0.0, 0.0, 0.0])
    swarm.add_drone(follower, offset=[-2.0, 0.0, 0.0])
    # два перекрывающихся препятствия накрывают точку формации (-2, 0)
    swarm.add_obstacle(Obstacle(center=[-2.0, 0.3, 0.0], radius=1.0))
    swarm.add_obstacle(Obstacle(center=[-2.0, -1.2, 0.0], radius=1.0))

    target = swarm.formation_target(follower)

    for o in swarm.obstacles:
        assert o.distance_from(target) >= swarm.slot_clearance - 1e-9


def test_follower_not_squeezed_into_neighbour():
    """Фильтр безопасности: внутри safe_distance дрон не сближается с соседом."""
    swarm = Swarm(goal_position=[0.0, 0.0, 0.0])
    a = Drone(1, 0.0, 0.0, 0.0, is_leader=True)
    b = Drone(2, 1.2, 0.0, 0.0)
    swarm.add_drone(a, offset=[0.0, 0.0, 0.0])
    swarm.add_drone(b, offset=[0.0, 0.0, 0.0])

    v = swarm.collision_avoidance.filter_velocity(b, np.array([-2.0, 1.0, 0.0]), swarm.drones)

    assert v[0] >= 0.0  # составляющая к соседу убрана
    assert v[1] == pytest.approx(1.0)  # движение вбок сохранено
