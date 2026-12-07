import numpy as np
import pytest

from intercept.config import Config
from intercept.core.dynamics import PointMassDynamics
from intercept.core.types import AgentState
from intercept.swarm.navigation import Neighbor, make_navigator
from intercept.swarm.navigation.orca_lp import orca_line, solve_orca
from intercept.world.generator import generate_world
from intercept.world.grid import OccupancyGrid

N_DRONES = 8
LOG = False


def crossing_episode(nav_type: str, seed: int, density: float = 0.1, t_max: float = 70.0):
    """8 дронов летят «крест-накрест» через лес колонн: старты на окружности, цели — напротив.
    Возвращает (число столкновений, все ли долетели)."""
    cfg = Config()
    cfg.world.density = density
    cfg.swarm.n = 0
    cfg.swarm.controller.navigator.type = nav_type
    w = generate_world(cfg.world, 0, np.random.default_rng(seed), seed)
    grid = OccupancyGrid.from_world(w, 0.5, 1.5, w.flight_z)
    centre = w.size[:2] / 2
    rng = np.random.default_rng(seed)
    ang0 = rng.uniform(0, 2 * np.pi)
    starts, goals = [], []
    for k in range(N_DRONES):
        a = ang0 + 2 * np.pi * k / N_DRONES
        for rad in (38.0, 34.0, 30.0, 26.0, 22.0):
            p = centre + rad * np.array([np.cos(a), np.sin(a)])
            p = grid.to_world(grid.nearest_free(grid.to_cell(p)))
            q = centre - rad * np.array([np.cos(a), np.sin(a)])
            q = grid.to_world(grid.nearest_free(grid.to_cell(q)))
            if np.linalg.norm(p - q) > 30:
                break
        starts.append(np.append(p, w.flight_z))
        goals.append(np.append(q, w.flight_z))
    nav = make_navigator(cfg)
    nav.reset(w)
    v_p = cfg.evader.dynamics.v_max * cfg.swarm.speed_ratio
    dyn = PointMassDynamics(v_p, cfg.swarm.a_max, cfg.swarm.max_turn_rate, 0.0, cfg.game.dt)
    drones = [AgentState(p.copy(), np.zeros(3)) for p in starts]
    r = cfg.game.drone_radius
    collisions = 0
    dead = [False] * N_DRONES
    t = 0.0
    while t < t_max:
        cmds = []
        for i, d in enumerate(drones):
            nbs = [Neighbor(o.pos, o.vel) for j, o in enumerate(drones) if j != i and not dead[j]]
            cmds.append(nav.command(i, d, goals[i], nbs, t) if not dead[i] else np.zeros(3))
        drones = [
            dyn.step(d, c) if not dead[i] else d for i, (d, c) in enumerate(zip(drones, cmds, strict=True))
        ]
        t += cfg.game.dt
        for i, d in enumerate(drones):
            if dead[i]:
                continue
            hit = w.collides(d.pos, r)
            for j in range(i):
                if not dead[j] and np.linalg.norm(d.pos - drones[j].pos) < 2 * r:
                    hit = True
                    dead[j] = True
            if hit:
                dead[i] = True
                collisions += 1
                if LOG:
                    print(
                        "collision",
                        i,
                        round(t, 1),
                        d.pos[:2].round(1),
                        "clr",
                        round(w.clearance(d.pos), 2),
                        "vel",
                        d.vel[:2].round(1),
                    )
        if all(dead[i] or np.linalg.norm(d.pos - goals[i]) < 2.0 for i, d in enumerate(drones)):
            break
    if LOG:
        print(
            "final dist",
            [round(float(np.linalg.norm(d.pos - goals[i])), 1) for i, d in enumerate(drones)],
            "dead",
            dead,
            "t",
            round(t, 1),
        )
    arrived = all(not dead[i] and np.linalg.norm(d.pos - goals[i]) < 3.0 for i, d in enumerate(drones))
    return collisions, arrived


def _episode(args):
    return crossing_episode(*args)


def _clean_fraction(nav_type, n, density=0.1):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=min(n, 12)) as ex:
        res = list(ex.map(_episode, [(nav_type, s, density) for s in range(n)]))
    return sum(r[0] == 0 for r in res) / n


@pytest.mark.slow
def test_orca_crossing_through_forest_is_collision_free():
    """Критерий В1: 8 дронов крест-накрест через лес колонн без столкновений в >= 98 % эпизодов."""
    assert _clean_fraction("orca", 40) >= 0.98


@pytest.mark.slow
def test_orca_crossing_dense_forest():
    assert _clean_fraction("orca", 12, density=0.25) >= 0.7


@pytest.mark.slow
def test_apf_crossing_baseline():
    """APF — базовый навигатор: расхождение дронов хуже, чем у ORCA (см. README)."""
    assert _clean_fraction("apf", 12) >= 0.6


def test_orca_head_on_swap_without_collision():
    """Два дрона лоб в лоб на пустой карте расходятся."""
    cfg = Config()
    cfg.world.density = 0.0
    cfg.swarm.n = 0
    w = generate_world(cfg.world, 0, np.random.default_rng(0), 0)
    nav = make_navigator(cfg)
    nav.reset(w)
    z = w.flight_z
    dyn = PointMassDynamics(8.5, 8.0, 3.0, 0.0, 0.05)
    a, b = (
        AgentState(np.array([20.0, 50.0, z]), np.zeros(3)),
        AgentState(np.array([80.0, 50.0, z]), np.zeros(3)),
    )
    ga, gb = np.array([80.0, 50.0, z]), np.array([20.0, 50.0, z])
    dmin = 1e9
    for k in range(600):
        ca = nav.command(0, a, ga, [Neighbor(b.pos, b.vel)], k * 0.05)
        cb = nav.command(1, b, gb, [Neighbor(a.pos, a.vel)], k * 0.05)
        a, b = dyn.step(a, ca), dyn.step(b, cb)
        dmin = min(dmin, float(np.linalg.norm(a.pos - b.pos)))
    assert dmin > 1.0
    assert np.linalg.norm(a.pos - ga) < 3 and np.linalg.norm(b.pos - gb) < 3


def test_subgoal_escapes_local_minimum():
    """Стена между дроном и целью: прямое притяжение застряло бы, подцель A* обходит."""
    from intercept.core.geometry import Box
    from intercept.core.types import Goal
    from intercept.world.world import World

    cfg = Config()
    cfg.swarm.n = 0
    wall = Box(np.array([50.0, 40.0, 15.0]), np.array([4.0, 70.0, 30.0]), 0.0)  # y от 5 до 75
    w = World(
        np.array([100.0, 100.0, 30.0]),
        [wall],
        [Goal(np.array([90.0, 50.0, 10.0]), 3.0)],
        0,
        np.array([10.0, 50.0, 10.0]),
        flight_z=10.0,
    )
    nav = make_navigator(cfg)
    nav.reset(w)
    dyn = PointMassDynamics(8.5, 8.0, 3.0, 0.0, 0.05)
    d = AgentState(np.array([10.0, 50.0, 10.0]), np.zeros(3))
    goal = np.array([90.0, 50.0, 10.0])
    for k in range(1500):
        d = dyn.step(d, nav.command(0, d, goal, [], k * 0.05))
        assert not w.collides(d.pos, 0.5)
    assert np.linalg.norm(d.pos - goal) < 3.0


def test_orca_lp_respects_constraint():
    # сосед прямо по курсу, предпочтительная скорость — на него: новая скорость не ведёт к столкновению
    rel = np.array([10.0, 0.0])
    line = orca_line(rel, np.array([8.0, 0.0]), np.array([8.0, 0.0]), 1.4, 3.0, 0.05)
    v = solve_orca([line], 8.5, np.array([8.0, 0.0]))
    assert np.linalg.norm(v) <= 8.5 + 1e-9
    d, q = line.direction, line.point - v
    assert d[0] * q[1] - d[1] * q[0] <= 1e-9  # лежит в допустимой полуплоскости
