"""Чтение и проверка YAML-конфигов игры (type: interception).

Пример — configs/interception_01_basic.yaml. Необязательные поля:
    game.test_scenario: true               — разрешить старт в зоне цели / перехвата;
    game.require_slower_interceptors: false — разрешить перехватчиков быстрее нарушителя;
    intruder.id                             — по умолчанию 0;
    interceptors.agents[].max_velocity      — индивидуальная скорость;
    interceptors.safe_distance, k_avoidance — расхождение перехватчиков;
    navigation.k_obstacle, sensor_range     — обход препятствий (APF);
    obstacles[].influence_radius            — по умолчанию 2 * radius.
Все ошибки собираются и выдаются одним ConfigError.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..obstacle import Obstacle
from ..utils import load_config, parse_position
from .controllers import CONTROLLERS, make_controller
from .game import AgentSpec, GameRules, InterceptionGame
from .state import INTERCEPTOR, INTRUDER

GAME_TYPE = "interception"


class ConfigError(ValueError):
    """Некорректный конфиг игры; errors — список всех найденных проблем."""

    def __init__(self, errors: List[str]) -> None:
        self.errors = list(errors)
        super().__init__("Некорректный конфиг игры:\n  - " + "\n  - ".join(self.errors))


def is_interception_config(config: Any) -> bool:
    return isinstance(config, dict) and config.get("type") == GAME_TYPE


# ----------------------------------------------------------------------
# Проверка
# ----------------------------------------------------------------------
def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _positive(section: Dict, key: str, where: str, errors: List[str],
              default: Optional[float] = None) -> Optional[float]:
    v = section.get(key, default)
    if not _is_number(v) or v <= 0:
        errors.append(f"{where}.{key} должно быть положительным числом (получено {v!r})")
        return None
    return float(v)


def _position(value: Any, where: str, errors: List[str]) -> Optional[np.ndarray]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) not in (2, 3)
        or not all(_is_number(c) for c in value)
    ):
        errors.append(f"{where} должно быть списком из 2–3 конечных чисел (получено {value!r})")
        return None
    return np.array(parse_position(value))


def _controller(section: Dict, where: str, role: str, default: str,
                errors: List[str]) -> None:
    name = section.get("controller", default)
    if name not in CONTROLLERS:
        errors.append(f"{where}.controller: неизвестный контроллер {name!r}; "
                      f"доступны: {sorted(CONTROLLERS)}")
    elif CONTROLLERS[name][1] != role:
        errors.append(f"{where}.controller: {name!r} не предназначен для роли {role}")


def _section(config: Dict, key: str, errors: List[str], required: bool = True) -> Dict:
    v = config.get(key)
    if v is None and not required:
        return {}
    if not isinstance(v, dict):
        errors.append(f"отсутствует или некорректен раздел {key}")
        return {}
    return v


def validate_config(config: Any) -> List[str]:
    """Список проблем конфига (пустой — конфиг корректен)."""
    if not isinstance(config, dict):
        return ["конфиг должен быть YAML-словарём"]
    errors: List[str] = []
    if config.get("type") != GAME_TYPE:
        errors.append(f"type должно быть {GAME_TYPE!r} (получено {config.get('type')!r})")

    game = _section(config, "game", errors)
    intruder = _section(config, "intruder", errors)
    interceptors = _section(config, "interceptors", errors)
    navigation = _section(config, "navigation", errors, required=False)

    # --- правила игры
    dt = _positive(game, "dt", "game", errors)
    time_limit = _positive(game, "time_limit", "game", errors)
    capture_radius = _positive(game, "capture_radius", "game", errors)
    goal_radius = _positive(game, "goal_radius", "game", errors)
    if dt is not None and time_limit is not None and dt > time_limit:
        errors.append("game.dt не может превышать game.time_limit")
    for key in ("test_scenario", "require_slower_interceptors"):
        if key in game and not isinstance(game[key], bool):
            errors.append(f"game.{key} должно быть true/false")
    test_scenario = game.get("test_scenario", False) is True
    require_slower = game.get("require_slower_interceptors", True) is not False

    for key in ("k_obstacle", "sensor_range"):
        if key in navigation:
            _positive(navigation, key, "navigation", errors)

    # --- нарушитель
    intruder_id = intruder.get("id", 0)
    if not isinstance(intruder_id, int) or isinstance(intruder_id, bool):
        errors.append(f"intruder.id должно быть целым (получено {intruder_id!r})")
    start = _position(intruder.get("start_position"), "intruder.start_position", errors)
    goal = _position(intruder.get("goal_position"), "intruder.goal_position", errors)
    v_intruder = _positive(intruder, "max_velocity", "intruder", errors)
    _controller(intruder, "intruder", INTRUDER, "direct_to_goal", errors)

    # --- перехватчики
    v_group = interceptors.get("max_velocity")
    _controller(interceptors, "interceptors", INTERCEPTOR, "direct_pursuit", errors)
    for key in ("safe_distance", "k_avoidance"):
        if key in interceptors:
            _positive(interceptors, key, "interceptors", errors)
    agents = interceptors.get("agents")
    if not isinstance(agents, list) or not agents:
        errors.append("interceptors.agents должен быть непустым списком")
        agents = []

    ids = [intruder_id]
    starts = []  # (id, позиция, скорость)
    for i, a in enumerate(agents):
        where = f"interceptors.agents[{i}]"
        if not isinstance(a, dict):
            errors.append(f"{where} должен быть словарём")
            continue
        aid = a.get("id")
        if not isinstance(aid, int) or isinstance(aid, bool):
            errors.append(f"{where}.id должно быть целым (получено {aid!r})")
        elif aid in ids:
            errors.append(f"{where}.id = {aid} уже используется")
        ids.append(aid)
        pos = _position(a.get("start_position"), f"{where}.start_position", errors)
        v = _positive(a, "max_velocity", where, errors, default=v_group)
        starts.append((aid, pos, v))

    # --- препятствия
    obstacles_cfg = config.get("obstacles") or []
    obstacles: List[Obstacle] = []
    if not isinstance(obstacles_cfg, list):
        errors.append("obstacles должен быть списком")
        obstacles_cfg = []
    for i, o in enumerate(obstacles_cfg):
        where = f"obstacles[{i}]"
        if not isinstance(o, dict):
            errors.append(f"{where} должен быть словарём")
            continue
        center = _position(o.get("center"), f"{where}.center", errors)
        radius = _positive(o, "radius", where, errors)
        influence = o.get("influence_radius")
        if influence is not None and (
            not _is_number(influence) or radius is None or influence < radius
        ):
            errors.append(f"{where}.influence_radius должен быть числом >= radius")
            influence = None
        if center is not None and radius is not None:
            obstacles.append(Obstacle(center, radius, influence))

    # --- согласованность сцены (только если базовые поля корректны)
    positions = [p for p in [start, goal] + [s[1] for s in starts] if p is not None]
    if positions and len({round(float(p[2]), 9) for p in positions}) > 1:
        errors.append("игра двумерная: все стартовые позиции и цель должны быть "
                      "на одной высоте z")

    if require_slower and v_intruder is not None:
        for aid, _pos, v in starts:
            if v is not None and v > v_intruder:
                errors.append(
                    f"перехватчик {aid}: max_velocity {v} > скорости нарушителя "
                    f"{v_intruder} (условие v_interceptor <= v_intruder; "
                    "отключается game.require_slower_interceptors: false)"
                )

    def inside_obstacle(p: np.ndarray) -> bool:
        return any(o.inside([p[0], p[1], o.center[2]]) for o in obstacles)

    if goal is not None and inside_obstacle(goal):
        errors.append("цель внутри препятствия")
    if start is not None and inside_obstacle(start):
        errors.append("нарушитель стартует внутри препятствия")
    for aid, pos, _v in starts:
        if pos is not None and inside_obstacle(pos):
            errors.append(f"перехватчик {aid} стартует внутри препятствия")

    if not test_scenario and start is not None:
        if goal is not None and goal_radius is not None \
                and np.linalg.norm(start - goal) <= goal_radius:
            errors.append("нарушитель стартует внутри goal_radius "
                          "(допустимо только при game.test_scenario: true)")
        if capture_radius is not None:
            for aid, pos, _v in starts:
                if pos is not None and np.linalg.norm(pos - start) <= capture_radius:
                    errors.append(f"перехватчик {aid} стартует в зоне перехвата "
                                  "(допустимо только при game.test_scenario: true)")
    return errors


# ----------------------------------------------------------------------
# Построение игры
# ----------------------------------------------------------------------
def build_game(config: Dict) -> InterceptionGame:
    """Создание InterceptionGame из словаря конфига (с проверкой)."""
    errors = validate_config(config)
    if errors:
        raise ConfigError(errors)

    game_cfg = config["game"]
    intruder_cfg = config["intruder"]
    icpt_cfg = config["interceptors"]
    nav = config.get("navigation") or {}
    nav_params = {k: nav[k] for k in ("k_obstacle", "sensor_range") if k in nav}
    pursuit_params = {k: icpt_cfg[k] for k in ("safe_distance", "k_avoidance") if k in icpt_cfg}

    rules = GameRules(
        dt=float(game_cfg["dt"]),
        time_limit=float(game_cfg["time_limit"]),
        capture_radius=float(game_cfg["capture_radius"]),
        goal_radius=float(game_cfg["goal_radius"]),
    )
    intruder = AgentSpec(
        id=int(intruder_cfg.get("id", 0)),
        start_position=tuple(parse_position(intruder_cfg["start_position"])),
        max_velocity=float(intruder_cfg["max_velocity"]),
        controller=make_controller(
            intruder_cfg.get("controller", "direct_to_goal"), **nav_params
        ),
    )
    interceptors = [
        AgentSpec(
            id=int(a["id"]),
            start_position=tuple(parse_position(a["start_position"])),
            max_velocity=float(a.get("max_velocity", icpt_cfg.get("max_velocity"))),
            controller=make_controller(
                icpt_cfg.get("controller", "direct_pursuit"), **nav_params, **pursuit_params
            ),
        )
        for a in icpt_cfg["agents"]
    ]
    obstacles = [
        Obstacle(
            center=parse_position(o["center"]),
            radius=o["radius"],
            influence_radius=o.get("influence_radius"),
        )
        for o in config.get("obstacles") or []
    ]
    return InterceptionGame(
        rules,
        goal=parse_position(intruder_cfg["goal_position"]),
        intruder=intruder,
        interceptors=interceptors,
        obstacles=obstacles,
        name=str(config.get("name", GAME_TYPE)),
    )


def load_game(path: str | Path) -> InterceptionGame:
    """Загрузка и проверка YAML-конфига игры."""
    return build_game(load_config(str(path)))
