"""Загрузка и проверка YAML-конфигов игры перехвата."""

from __future__ import annotations

import copy

import pytest
import yaml

from swarm_sim.interception import (
    ConfigError,
    InterceptionGame,
    build_game,
    is_interception_config,
    load_game,
    validate_config,
)
from swarm_sim.utils import load_config

from .test_interception_game import basic_config


def errors_for(mutate):
    cfg = copy.deepcopy(basic_config())
    mutate(cfg)
    return validate_config(cfg)


def test_valid_config_loads_from_file(tmp_path):
    path = tmp_path / "game.yaml"
    path.write_text(yaml.safe_dump(basic_config(), allow_unicode=True), encoding="utf-8")
    game = load_game(path)
    assert isinstance(game, InterceptionGame)
    assert game.rules.dt == 0.1 and game.rules.capture_radius == 0.8
    assert [s.id for s in game.interceptor_specs] == [101, 102]
    assert all(s.max_velocity == 1.8 for s in game.interceptor_specs)


def test_type_detection(configs_dir):
    assert is_interception_config(load_config(str(configs_dir / "interception_01_basic.yaml")))
    assert not is_interception_config(
        load_config(str(configs_dir / "scenario_02_with_obstacle.yaml"))
    )


def test_swarm_config_rejected():
    assert validate_config({"name": "x", "leader": {}})


@pytest.mark.parametrize("key, value", [
    ("dt", 0.0), ("dt", -0.1), ("time_limit", 0), ("capture_radius", -1.0),
    ("goal_radius", "big"), ("dt", float("nan")), ("dt", True),
])
def test_rules_must_be_positive(key, value):
    errs = errors_for(lambda c: c["game"].__setitem__(key, value))
    assert any(f"game.{key}" in e for e in errs)


def test_dt_not_greater_than_time_limit():
    assert errors_for(lambda c: c["game"].update(dt=5.0, time_limit=1.0))


def test_duplicate_ids():
    def mutate(c):
        c["interceptors"]["agents"][1]["id"] = 101
    assert any("уже используется" in e for e in errors_for(mutate))


def test_interceptor_id_clashes_with_intruder():
    def mutate(c):
        c["intruder"]["id"] = 101
    assert any("уже используется" in e for e in errors_for(mutate))


@pytest.mark.parametrize("bad", [
    [1.0], [1.0, 2.0, 3.0, 4.0], ["a", 0.0, 2.0], [float("nan"), 0.0, 2.0], None, "0,0,2",
])
def test_bad_coordinates(bad):
    def mutate(c):
        c["interceptors"]["agents"][0]["start_position"] = bad
    assert any("start_position" in e for e in errors_for(mutate))


def test_positions_must_share_altitude():
    def mutate(c):
        c["interceptors"]["agents"][0]["start_position"] = [16.0, 6.0, 5.0]
    assert any("высоте" in e for e in errors_for(mutate))


def test_start_inside_capture_zone_rejected_unless_test_scenario():
    def mutate(c):
        c["interceptors"]["agents"][0]["start_position"] = [0.5, 0.0, 2.0]
    assert any("зоне перехвата" in e for e in errors_for(mutate))

    def mutate_test(c):
        mutate(c)
        c["game"]["test_scenario"] = True
    assert errors_for(mutate_test) == []


def test_start_inside_goal_rejected():
    def mutate(c):
        c["intruder"]["goal_position"] = [0.3, 0.0, 2.0]
    assert any("goal_radius" in e for e in errors_for(mutate))


def test_faster_interceptor_rejected_by_default():
    def mutate(c):
        c["interceptors"]["agents"][0]["max_velocity"] = 2.5
    assert any("v_interceptor <= v_intruder" in e for e in errors_for(mutate))

    def mutate_allowed(c):
        mutate(c)
        c["game"]["require_slower_interceptors"] = False
    assert errors_for(mutate_allowed) == []


def test_equal_speed_allowed():
    assert errors_for(lambda c: c["interceptors"].__setitem__("max_velocity", 2.0)) == []


def test_unknown_or_wrong_role_controller():
    assert errors_for(lambda c: c["intruder"].__setitem__("controller", "teleport"))
    assert errors_for(lambda c: c["intruder"].__setitem__("controller", "direct_pursuit"))


def test_obstacle_checks():
    def bad_radius(c):
        c["obstacles"] = [{"center": [5.0, 5.0, 0.0], "radius": 0.0}]
    assert errors_for(bad_radius)

    def goal_inside(c):
        c["obstacles"] = [{"center": [20.0, 0.0, 0.0], "radius": 1.0}]
    assert any("цель внутри" in e for e in errors_for(goal_inside))


def test_missing_interceptors():
    assert errors_for(lambda c: c["interceptors"].__setitem__("agents", []))


def test_build_game_raises_all_errors_at_once():
    cfg = basic_config()
    cfg["game"]["dt"] = -1
    cfg["interceptors"]["agents"][1]["id"] = 101
    with pytest.raises(ConfigError) as info:
        build_game(cfg)
    assert len(info.value.errors) >= 2
