"""Игра «нарушитель против перехватчиков»: исходы, метрики, контроллеры."""

from __future__ import annotations

import copy
import csv
import json

import numpy as np
import pytest

from swarm_sim.interception import (
    AgentSpec,
    DirectPursuit,
    DirectToGoal,
    GameRules,
    InterceptionGame,
    Outcome,
    build_game,
    export_episode,
    load_game,
)
from swarm_sim.interception.game import first_contact_time, min_distance_on_segment


class Constant:
    """Тестовый контроллер: постоянная скорость (0 — висеть на месте)."""

    def __init__(self, velocity=(0.0, 0.0, 0.0)) -> None:
        self.velocity = np.array(velocity, dtype=float)

    def compute_velocity(self, agent, state):
        return self.velocity


def make_game(interceptors, *, goal=(20.0, 0.0, 2.0), intruder_controller=None,
              dt=0.1, time_limit=60.0, capture_radius=0.8, goal_radius=0.5,
              intruder_speed=2.0):
    """interceptors: [(id, (x, y), speed, controller | None)]."""
    rules = GameRules(dt=dt, time_limit=time_limit,
                      capture_radius=capture_radius, goal_radius=goal_radius)
    intruder = AgentSpec(1, (0.0, 0.0, 2.0), intruder_speed,
                         intruder_controller or DirectToGoal())
    specs = [
        AgentSpec(aid, (xy[0], xy[1], 2.0), speed, ctrl or DirectPursuit())
        for aid, xy, speed, ctrl in interceptors
    ]
    return InterceptionGame(rules, goal, intruder, specs)


def basic_config():
    return {
        "name": "basic", "type": "interception",
        "game": {"dt": 0.1, "time_limit": 60.0, "capture_radius": 0.8, "goal_radius": 0.5},
        "intruder": {"start_position": [0.0, 0.0, 2.0], "goal_position": [20.0, 0.0, 2.0],
                     "max_velocity": 2.0, "controller": "direct_to_goal"},
        "interceptors": {"max_velocity": 1.8, "controller": "direct_pursuit", "agents": [
            {"id": 101, "start_position": [16.0, 6.0, 2.0]},
            {"id": 102, "start_position": [12.0, -3.0, 2.0]},
        ]},
        "obstacles": [],
    }


# ----------------------------------------------------------------------
# Исходы
# ----------------------------------------------------------------------
@pytest.mark.parametrize("dt", [0.5, 0.1, 0.01])
def test_guaranteed_capture_head_on(dt):
    # лобовое сближение: 10 м, скорость сближения 2 + 1.5 = 3.5 м/с
    game = make_game([(101, (10.0, 0.0), 1.5, None)], dt=dt)
    s = game.run()
    assert s["outcome"] == "CAPTURE"
    assert s["captor_id"] == 101
    # момент найден интерполяцией внутри шага, а не по сетке dt
    assert game.result.capture_time == pytest.approx((10.0 - 0.8) / 3.5, abs=1e-8)
    assert s["end_time"] == s["capture_time"]
    assert s["min_interceptor_intruder_distance"] == pytest.approx(0.8, abs=1e-6)


def test_guaranteed_breakthrough():
    game = make_game([(101, (-20.0, 0.0), 1.5, None)])
    s = game.run()
    assert s["outcome"] == "BREAKTHROUGH"
    assert s["capture_time"] is None and s["captor_id"] is None
    assert s["end_time"] == pytest.approx((20.0 - 0.5) / 2.0, abs=1e-6)
    assert s["min_intruder_goal_distance"] == pytest.approx(0.5, abs=1e-6)


def test_timeout():
    game = make_game([(101, (-20.0, 0.0), 1.5, None)], time_limit=3.0)
    s = game.run()
    assert s["outcome"] == "TIMEOUT"
    assert s["end_time"] == pytest.approx(3.0)
    assert s["capture_time"] is None
    assert s["min_intruder_goal_distance"] == pytest.approx(20.0 - 2.0 * 3.0, abs=1e-6)


def test_time_limit_not_multiple_of_dt():
    game = make_game([(101, (-20.0, 0.0), 1.5, None)], dt=0.3, time_limit=1.0)
    assert game.run()["end_time"] == pytest.approx(1.0)


def test_capture_wins_simultaneous_breakthrough():
    # неподвижный перехватчик в центре цели при равных радиусах:
    # нарушитель входит в обе зоны в один и тот же момент
    game = make_game([(101, (20.0, 0.0), 1.0, Constant())], goal_radius=0.8,
                     capture_radius=0.8)
    s = game.run()
    assert s["outcome"] == "CAPTURE"
    assert s["captor_id"] == 101


# ----------------------------------------------------------------------
# Пороги
# ----------------------------------------------------------------------
def test_first_contact_time_tangent_counts_as_contact():
    # минимум |(-1 + s, 0.5)| = 0.5 ровно в s = 1 — касание считается перехватом
    s = first_contact_time([-1.0, 0.5, 0.0], [1.0, 0.0, 0.0], 0.5, 2.0)
    assert s == pytest.approx(1.0, abs=1e-4)
    assert first_contact_time([-1.0, 0.5001, 0.0], [1.0, 0.0, 0.0], 0.5, 2.0) is None
    # контакт за пределами шага не засчитывается
    assert first_contact_time([-1.0, 0.5, 0.0], [1.0, 0.0, 0.0], 0.5, 0.9) is None


def test_first_contact_time_on_boundary_at_start():
    assert first_contact_time([0.8, 0.0, 0.0], [1.0, 0.0, 0.0], 0.8, 0.1) == 0.0


def test_start_exactly_at_capture_radius_is_capture():
    cfg = basic_config()
    cfg["game"]["test_scenario"] = True
    cfg["interceptors"]["agents"][0]["start_position"] = [0.8, 0.0, 2.0]
    game = build_game(cfg)
    assert game.is_over
    s = game.summary()
    assert s["outcome"] == "CAPTURE"
    assert s["capture_time"] == 0.0
    assert s["captor_id"] == 101


def test_start_exactly_at_goal_radius_is_breakthrough():
    cfg = basic_config()
    cfg["game"]["test_scenario"] = True
    cfg["intruder"]["goal_position"] = [0.5, 0.0, 2.0]
    assert build_game(cfg).summary()["outcome"] == "BREAKTHROUGH"


def test_min_distance_on_segment():
    assert min_distance_on_segment([-1.0, 3.0, 0.0], [2.0, 0.0, 0.0], 1.0) == pytest.approx(3.0)
    # ближайшая точка вне отрезка — берётся конец интервала
    assert min_distance_on_segment([-1.0, 3.0, 0.0], [2.0, 0.0, 0.0], 0.25) == \
        pytest.approx(np.hypot(0.5, 3.0))


# ----------------------------------------------------------------------
# Метрики
# ----------------------------------------------------------------------
def test_captor_id_with_several_interceptors():
    # неподвижные перехватчики вдоль курса; первым на пути — 102
    game = make_game([
        (101, (12.0, 0.5), 1.0, Constant()),
        (102, (8.0, -0.7), 1.0, Constant()),
        (103, (5.0, 3.0), 1.0, Constant()),
    ])
    s = game.run()
    assert s["outcome"] == "CAPTURE"
    assert s["captor_id"] == 102
    assert game.result.capture_time == pytest.approx(
        (8.0 - np.sqrt(0.8**2 - 0.7**2)) / 2.0, abs=1e-8)


def test_captor_tie_resolved_by_smaller_id():
    game = make_game([
        (105, (8.0, 0.7), 1.0, Constant()),
        (103, (8.0, -0.7), 1.0, Constant()),
    ])
    assert game.run()["captor_id"] == 103


def test_min_goal_distance_is_minimum_over_episode():
    # нарушитель летит мимо цели (10, 3); ближайшая точка x=10 лежит внутри шага
    game = make_game([(101, (-30.0, 0.0), 0.1, Constant())],
                     goal=(10.0, 3.0, 2.0), dt=0.3, time_limit=9.0,
                     intruder_controller=Constant((2.0, 0.0, 0.0)))
    s = game.run()
    assert s["outcome"] == "TIMEOUT"
    final = game.state().intruder_goal_distance()
    assert final > 5.0
    sampled = game.recorder.goal_distances().min()
    assert sampled > 3.0
    assert s["min_intruder_goal_distance"] == pytest.approx(3.0, abs=1e-8)


def test_finished_game_does_not_change():
    game = make_game([(101, (10.0, 0.0), 1.5, None)])
    game.run()
    before = copy.deepcopy(game.summary())
    state = game.state()
    n_frames = len(game.recorder.frames)
    for _ in range(5):
        game.step()
    after = game.state()
    assert game.summary() == before
    assert after.t == state.t
    for a, b in zip(state.agents, after.agents):
        assert np.array_equal(a.position, b.position)
    assert len(game.recorder.frames) == n_frames


def test_reset_restores_start():
    game = build_game(basic_config())
    first = game.run()
    game.reset()
    assert game.outcome is Outcome.RUNNING and game.t == 0.0
    assert game.run() == first


# ----------------------------------------------------------------------
# Полная информация
# ----------------------------------------------------------------------
class Spy:
    def __init__(self, inner, log):
        self.inner, self.log = inner, log

    def compute_velocity(self, agent, state):
        self.log.append((agent, state))
        return self.inner.compute_velocity(agent, state)


def test_controllers_receive_exact_state_of_all_agents():
    log = []
    game = make_game(
        [(101, (8.0, -6.0), 1.8, Spy(DirectPursuit(), log)),
         (102, (12.0, 5.0), 1.8, Spy(DirectPursuit(), log))],
        intruder_controller=Spy(DirectToGoal(), log),
    )
    for _ in range(10):
        truth = {aid: d.position.copy() for aid, d in game._drones.items()}
        log.clear()
        game.step()
        assert sorted(a.id for a, _ in log) == [1, 101, 102]
        for agent, state in log:
            assert {a.id for a in state.agents} == {1, 101, 102}
            assert np.array_equal(agent.position, truth[agent.id])
            for a in state.agents:
                assert np.array_equal(a.position, truth[a.id])
        # все контроллеры одного шага видят один и тот же снимок
        assert len({id(state) for _, state in log}) == 1


def test_game_state_is_read_only():
    state = make_game([(101, (10.0, 0.0), 1.5, None)]).state()
    with pytest.raises(ValueError):
        state.intruder.position[0] = 5.0
    with pytest.raises(AttributeError):
        state.t = 1.0  # type: ignore[misc]


def test_speed_limited_and_planar():
    class Wild:
        def compute_velocity(self, agent, state):
            return np.array([100.0, 0.0, 50.0])

    game = make_game([(101, (-20.0, 0.0), 1.5, None)], intruder_controller=Wild())
    game.step()
    v = game.state().intruder.velocity
    assert np.linalg.norm(v) == pytest.approx(2.0)
    assert v[2] == 0.0


# ----------------------------------------------------------------------
# Зависимость от dt
# ----------------------------------------------------------------------
def test_result_stable_when_dt_decreases():
    results = []
    for dt in (0.2, 0.1, 0.05, 0.01):
        cfg = basic_config()
        cfg["game"]["dt"] = dt
        results.append(build_game(cfg).run())
    assert {r["outcome"] for r in results} == {"CAPTURE"}
    assert {r["captor_id"] for r in results} == {102}
    times = [r["capture_time"] for r in results]
    assert max(times) - min(times) < 0.05


# ----------------------------------------------------------------------
# Сценарии и экспорт
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name, outcome", [
    ("interception_01_basic.yaml", "CAPTURE"),
    ("interception_02_obstacles.yaml", "BREAKTHROUGH"),
    ("interception_03_timeout.yaml", "TIMEOUT"),
])
def test_scenario_files(configs_dir, name, outcome):
    game = load_game(configs_dir / name)
    assert len(game.interceptor_specs) >= 2
    assert game.run()["outcome"] == outcome


def test_obstacles_are_avoided(configs_dir):
    game = load_game(configs_dir / "interception_02_obstacles.yaml")
    game.run()
    for spec in game._specs():
        path = game.recorder.positions(spec.id)
        for o in game.obstacles:
            dist = np.hypot(*(path[:, :2] - o.center[:2]).T)
            assert dist.min() > o.radius


def test_export_episode(tmp_path):
    game = build_game(basic_config())
    summary = game.run()
    paths = export_episode(game, tmp_path / "out")
    saved = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert saved == {"scenario": "basic", **summary}
    with open(paths["trajectory"], encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 * len(game.recorder.frames)
    assert {r["role"] for r in rows} == {"intruder", "interceptor"}
    assert rows[-1]["outcome"] == "CAPTURE"
    assert float(rows[-1]["time"]) == pytest.approx(summary["end_time"])
