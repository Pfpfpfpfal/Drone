import numpy as np
import pytest

from intercept.config import FailureConfig, GameConfig
from intercept.core.dynamics import PointMassDynamics
from intercept.core.geometry import Cylinder
from intercept.core.types import Goal, Outcome
from intercept.envs.game import Game
from intercept.world.world import World

Z = 10.0


def make_game(evader_start, goal, pursuers=(), obstacles=(), cfg=None, v_e=10.0, v_p=10.0):
    w = World(
        size=np.array([100.0, 100.0, 30.0]),
        obstacles=list(obstacles),
        goals=[Goal(np.array(goal, float), 3.0)],
        goal_true=0,
        evader_start=np.array(evader_start, float),
        pursuer_starts=np.array(pursuers, float).reshape(-1, 3),
        flight_z=Z,
    )
    cfg = cfg or GameConfig(dt=0.05, t_max=30.0, r_capture=2.0, drone_radius=0.5)
    ev = PointMassDynamics(v_e, 1000.0, 100.0, 0.0, cfg.dt)
    pu = PointMassDynamics(v_p, 1000.0, 100.0, 0.0, cfg.dt)
    return Game(w, cfg, ev, pu)


def run(game, e_dir, p_dirs=None, max_steps=2000):
    n = game.n_pursuers
    res = None
    for _ in range(max_steps):
        p_cmd = np.zeros((n, 3)) if p_dirs is None else np.asarray(p_dirs, float) * 10
        res = game.step(np.asarray(e_dir, float) * 10, p_cmd)
        if res.outcome.done:
            break
    return res


def test_breakthrough_time_is_interpolated():
    g = make_game([10, 50, Z], [60, 50, Z])
    res = run(g, [1, 0, 0])
    assert res.outcome is Outcome.BREAKTHROUGH
    # до края цели (r=3) — 47 м при 10 м/с (a_max огромно, но с 1-го шага скорость v)
    assert res.t == pytest.approx(4.7, abs=0.06)
    assert g.evader.pos[0] == pytest.approx(57.0, abs=0.1)


def test_capture_with_margin():
    g = make_game([10, 50, Z], [90, 50, Z], pursuers=[[50, 50, Z]])
    res = run(g, [1, 0, 0])
    assert res.outcome is Outcome.CAPTURE
    assert g.capture_margin == pytest.approx(90 - g.evader.pos[0])
    assert g.evader.pos[0] == pytest.approx(48.0, abs=0.1)  # r_capture = 2


def test_timeout():
    g = make_game([10, 50, Z], [90, 50, Z])
    res = run(g, [0, 0, 0])
    assert res.outcome is Outcome.TIMEOUT
    assert res.t == pytest.approx(30.0)


def test_evader_crash_on_obstacle():
    obs = Cylinder(np.array([40.0, 50.0, 15.0]), 3.0, 30.0)
    g = make_game([10, 50, Z], [90, 50, Z], obstacles=[obs])
    res = run(g, [1, 0, 0])
    assert res.outcome is Outcome.CRASH
    assert g.evader.pos[0] == pytest.approx(40 - 3 - 0.5, abs=0.1)


def test_low_obstacle_does_not_block_flight():
    obs = Cylinder(np.array([40.0, 50.0, 2.5]), 3.0, 5.0)  # ниже полёта (z = 10)
    g = make_game([10, 50, Z], [90, 50, Z], obstacles=[obs])
    assert run(g, [1, 0, 0]).outcome is Outcome.BREAKTHROUGH


def test_evader_crash_on_boundary():
    g = make_game([10, 50, Z], [90, 90, Z])
    assert run(g, [-1, 0, 0]).outcome is Outcome.CRASH


def test_pursuer_crash_does_not_end_episode():
    obs = Cylinder(np.array([30.0, 20.0, 15.0]), 3.0, 30.0)
    g = make_game([10, 50, Z], [90, 50, Z], pursuers=[[10, 20, Z], [10, 80, Z]], obstacles=[obs])
    res = run(g, [1, 0, 0], p_dirs=[[1, 0, 0], [0, 0, 0]], max_steps=200)
    assert g.pursuers[0].alive is False and g.pursuers[1].alive
    assert any(e.kind == "pursuer_crash" and e.agent == 0 for e in g.events)
    assert res.outcome is not Outcome.CRASH


def test_pursuer_collision_between_drones():
    g = make_game([10, 90, Z], [90, 90, Z], pursuers=[[20, 30, Z], [40, 30, Z]])
    run(g, [0, 0, 0], p_dirs=[[1, 0, 0], [-1, 0, 0]], max_steps=60)
    kinds = [e.kind for e in g.events]
    assert kinds.count("pursuer_collision") == 2
    assert not g.pursuers[0].alive and not g.pursuers[1].alive


def test_pursuer_out_of_bounds():
    g = make_game([50, 90, Z], [90, 90, Z], pursuers=[[5, 30, Z]])
    run(g, [0, 0, 0], p_dirs=[[-1, 0, 0]], max_steps=40)
    assert not g.pursuers[0].alive
    assert g.events[-1].kind == "pursuer_crash"


def test_failure_schedule():
    cfg = GameConfig(dt=0.05, t_max=30.0, failures=[FailureConfig(drone=1, time=1.0)])
    g = make_game([10, 90, Z], [90, 90, Z], pursuers=[[20, 30, Z], [40, 30, Z]], cfg=cfg)
    run(g, [0, 0, 0], max_steps=19)
    assert g.pursuers[1].alive
    run(g, [0, 0, 0], max_steps=5)
    assert not g.pursuers[1].alive and g.pursuers[0].alive
    assert any(e.kind == "failure" and e.agent == 1 for e in g.events)


def test_dead_pursuer_cannot_capture():
    obs = Cylinder(np.array([30.0, 50.0, 15.0]), 3.0, 30.0)
    # перехватчик стоит прямо на пути X за препятствием, но сам летит в препятствие
    g = make_game([10, 80, Z], [90, 80, Z], pursuers=[[10, 50, Z]], obstacles=[obs])
    res = run(g, [1, 0, 0], p_dirs=[[1, 0, 0]], max_steps=40)
    assert not g.pursuers[0].alive
    assert res.outcome is not Outcome.CAPTURE


def test_step_after_done_raises():
    g = make_game([10, 50, Z], [20, 50, Z])
    run(g, [1, 0, 0])
    with pytest.raises(RuntimeError):
        g.step(np.zeros(3), np.zeros((0, 3)))
