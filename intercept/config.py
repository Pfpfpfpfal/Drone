"""Конфиги (YAML -> dataclass) с проверкой схемы и понятными сообщениями об ошибках."""

from __future__ import annotations

import difflib
import math
import types
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


class ConfigError(ValueError):
    """Ошибка конфига; сообщение содержит полный путь к полю (например world.density)."""


# ---------------------------------------------------------------- схема ----
@dataclass
class ObstacleConfig:
    kinds: list[str] = field(default_factory=lambda: ["cylinder", "box"])
    radius_range: list[float] = field(default_factory=lambda: [1.5, 3.0])
    box_size_range: list[float] = field(default_factory=lambda: [3.0, 5.5])
    height_range: list[float] = field(default_factory=lambda: [20.0, 30.0])
    min_gap: float = 1.6  # минимальный зазор между препятствиями, м

    def validate(self) -> list[str]:
        e = []
        for k in self.kinds:
            if k not in ("cylinder", "box"):
                e.append(f"kinds: неизвестный тип '{k}' (допустимо: cylinder, box)")
        if not self.kinds:
            e.append("kinds: список не должен быть пустым")
        for name in ("radius_range", "box_size_range", "height_range"):
            r = getattr(self, name)
            if len(r) != 2 or not 0 < r[0] <= r[1]:
                e.append(f"{name}: нужен интервал [min, max], 0 < min <= max, получено {r}")
        if self.min_gap < 0:
            e.append("min_gap: не может быть отрицательным")
        return e


@dataclass
class WorldConfig:
    size: list[float] = field(default_factory=lambda: [100.0, 100.0, 30.0])
    dimension: str = "2.5d"  # "2.5d": все летают на flight_z; "3d": свободная высота
    flight_z: float = 10.0
    n_goals: int = 3
    goal_radius: float = 3.0
    goal_spacing: float = 15.0  # мин. расстояние между целями
    density: float = 0.10  # доля площади под препятствиями
    obstacles: ObstacleConfig = field(default_factory=ObstacleConfig)
    drone_clearance: float = 0.7  # запас вокруг дрона при проверке проходимости, м
    border_margin: float = 6.0  # отступ стартов и целей от границы
    start_x_frac: float = 0.15  # X стартует в левой доле карты
    goals_x_frac: float = 0.25  # цели — в правой доле карты
    swarm_x_range: list[float] = field(default_factory=lambda: [0.55, 0.85])
    swarm_spacing: float = 4.0
    grid_res: float = 0.5

    def validate(self) -> list[str]:
        e = []
        if len(self.size) != 3 or any(s <= 0 for s in self.size):
            e.append("size: нужны три положительных числа [x, y, z]")
        if self.dimension not in ("2.5d", "3d"):
            e.append("dimension: допустимо '2.5d' или '3d'")
        if not 0 <= self.density <= 0.5:
            e.append("density: должна быть в диапазоне [0, 0.5]")
        if self.n_goals < 1:
            e.append("n_goals: нужна хотя бы одна цель")
        if self.goal_radius <= 0:
            e.append("goal_radius: должен быть положительным")
        if len(self.size) == 3 and not 0 < self.flight_z < self.size[2]:
            e.append("flight_z: должна лежать внутри (0, size[2])")
        if len(self.swarm_x_range) != 2 or not 0 <= self.swarm_x_range[0] < self.swarm_x_range[1] <= 1:
            e.append("swarm_x_range: нужен интервал долей [a, b], 0 <= a < b <= 1")
        for name in ("start_x_frac", "goals_x_frac"):
            if not 0 < getattr(self, name) < 1:
                e.append(f"{name}: доля должна быть в (0, 1)")
        if self.grid_res <= 0:
            e.append("grid_res: должен быть положительным")
        return e


@dataclass
class DroneConfig:
    v_max: float = 10.0
    a_max: float = 8.0
    max_turn_rate: float = 3.0  # рад/с
    vz_max: float = 3.0  # используется только при dimension: 3d

    def validate(self) -> list[str]:
        e = []
        for n in ("v_max", "a_max", "max_turn_rate"):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должен быть положительным")
        if self.vz_max < 0:
            e.append("vz_max: не может быть отрицательным")
        return e


@dataclass
class DeceptiveConfig:
    """Хитрый X: летит к ложной цели до точки разворота, затем к настоящей."""

    mode: str = "fraction"  # fraction: разворот на доле пути; ambiguity: максимально долгая неоднозначность
    turn_fraction: float = 0.6  # (fraction) доля пути к ложной цели до разворота
    detour_budget: float = 0.3  # (ambiguity) допустимый крюк, доля длины кратчайшего пути к G
    fake_goal: int = -1  # индекс ложной цели; -1 — случайная из остальных

    def validate(self) -> list[str]:
        e = []
        if self.mode not in ("fraction", "ambiguity"):
            e.append("mode: допустимо 'fraction' или 'ambiguity'")
        if not 0 < self.turn_fraction <= 1:
            e.append("turn_fraction: должна быть в (0, 1]")
        if self.detour_budget < 0:
            e.append("detour_budget: не может быть отрицательным")
        if self.fake_goal < -1:
            e.append("fake_goal: индекс цели или -1")
        return e


@dataclass
class EvasiveConfig:
    """Уклоняющийся X: обходит перехватчиков, оказавшихся впереди по курсу."""

    base: str = "direct"  # базовое поведение: direct | deceptive
    r_evade: float = 25.0  # радиус реакции на перехватчика, м
    zone_margin: float = 3.0  # запас к r_capture для запретной зоны вокруг перехватчика, м
    replan_interval: float = 0.5  # не чаще, с
    front_half_angle_deg: float = 100.0  # «впереди по курсу»: угол к направлению движения
    repulsion_gain: float = 1.0  # сила мгновенного отталкивания от перехватчиков

    def validate(self) -> list[str]:
        e = []
        if self.base not in ("direct", "deceptive"):
            e.append("base: допустимо 'direct' или 'deceptive'")
        for n in ("r_evade", "replan_interval"):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должен быть положительным")
        if self.zone_margin < 0 or self.repulsion_gain < 0:
            e.append("zone_margin, repulsion_gain: не могут быть отрицательными")
        if not 0 < self.front_half_angle_deg <= 180:
            e.append("front_half_angle_deg: должен быть в (0, 180]")
        return e


@dataclass
class StyleConfig:
    """Б4: случайный «стиль» полёта на эпизод (разнообразие данных). Диапазоны [min, max]."""

    enabled: bool = False
    speed_frac: list[float] = field(default_factory=lambda: [0.8, 1.0])  # доля от v_max
    lookahead: list[float] = field(default_factory=lambda: [3.5, 7.0])  # м
    heading_noise: list[float] = field(default_factory=lambda: [0.0, 0.15])  # СКО шума курса, рад
    speed_noise: list[float] = field(default_factory=lambda: [0.0, 0.05])  # СКО шума скорости, доля
    noise_tau: float = 1.0  # время корреляции шума, с

    def validate(self) -> list[str]:
        e = []
        for n in ("speed_frac", "lookahead", "heading_noise", "speed_noise"):
            r = getattr(self, n)
            if len(r) != 2 or not 0 <= r[0] <= r[1]:
                e.append(f"{n}: нужен интервал [min, max], 0 <= min <= max, получено {r}")
        if self.speed_frac[0] <= 0 or self.lookahead[0] <= 0:
            e.append("speed_frac, lookahead: нижняя граница должна быть положительной")
        if self.noise_tau <= 0:
            e.append("noise_tau: должен быть положительным")
        return e


@dataclass
class EvaderConfig:
    policy: str = "direct"  # direct | deceptive | evasive
    dynamics: DroneConfig = field(default_factory=DroneConfig)
    lookahead: float = 5.0  # м, упреждение pure pursuit по пути
    plan_margins: list[float] = field(default_factory=lambda: [2.0, 1.5, 1.2, 0.7])  # запас облёта, м
    safety_margin: float = 0.25  # запас к радиусу дрона при проверке прямой видимости цели
    avoid_range: float = 1.2  # дистанция, с которой включается отталкивание от препятствий, м
    avoid_gain: float = 1.5
    turn_slowdown: float = 0.7  # замедление в крутом повороте, доля
    brake_decel_frac: float = 0.6  # доля a_max, на которую рассчитан тормозной путь до препятствия
    min_speed_frac: float = 0.3
    deceptive: DeceptiveConfig = field(default_factory=DeceptiveConfig)
    evasive: EvasiveConfig = field(default_factory=EvasiveConfig)
    style_randomization: StyleConfig = field(default_factory=StyleConfig)

    def validate(self) -> list[str]:
        e = []
        if self.policy not in ("direct", "deceptive", "evasive"):
            e.append(f"policy: неизвестная политика '{self.policy}' (допустимо: direct, deceptive, evasive)")
        for n in ("lookahead", "avoid_range"):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должен быть положительным")
        if not self.plan_margins or any(m <= 0 for m in self.plan_margins):
            e.append("plan_margins: непустой список положительных чисел")
        if self.safety_margin < 0 or self.avoid_gain < 0 or self.turn_slowdown < 0:
            e.append("safety_margin, avoid_gain, turn_slowdown: не могут быть отрицательными")
        if not 0 < self.brake_decel_frac <= 1:
            e.append("brake_decel_frac: должна быть в (0, 1]")
        if not 0 < self.min_speed_frac <= 1:
            e.append("min_speed_frac: должна быть в (0, 1]")
        return e


@dataclass
class PredictionConfig:
    """Параметры прогноза (общие для constant-velocity и байесовского)."""

    beta: float = 0.5  # резкость байесовского правдоподобия, 1/м лишнего пути
    margin: float = 0.7  # запас облёта при расчёте стоимостей и путей-гипотез, м
    horizon: float = 20.0  # длина прогноза, с
    dt: float = 0.5  # шаг по времени в траекториях-гипотезах, с
    replan_interval: float = 0.5  # как часто пересчитывать пути-гипотезы, с
    open_dirs: int = 3  # (без списка целей) сколько «открытых направлений» добавлять
    n_rays: int = 36  # (без списка целей) число лучей для поиска открытых направлений

    def validate(self) -> list[str]:
        e = []
        for n in ("beta", "margin", "horizon", "dt", "replan_interval"):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должен быть положительным")
        if self.dt > self.horizon:
            e.append("dt: не может быть больше horizon")
        if self.open_dirs < 0 or self.n_rays < 4:
            e.append("open_dirs >= 0, n_rays >= 4")
        return e


@dataclass
class AimConfig:
    """Стратегии прицеливания по ролям: pure_pursuit | pn | lead | apollonius."""

    tracker: str = "lead"
    blocker: str = "apollonius"
    lead_time: float = 1.5  # (lead) упреждение по прогнозу, с
    pn_gain: float = 4.0  # (pn) навигационная константа N
    pn_horizon: float = 0.5  # (pn) на сколько секунд вперёд применять ускорение, с

    def validate(self) -> list[str]:
        e = []
        ok = ("pure_pursuit", "pn", "lead", "apollonius")
        for n in ("tracker", "blocker"):
            if getattr(self, n) not in ok:
                e.append(f"{n}: допустимо {', '.join(ok)}")
        if self.lead_time < 0 or self.pn_horizon <= 0 or self.pn_gain <= 0:
            e.append("lead_time >= 0, pn_horizon > 0, pn_gain > 0")
        return e


@dataclass
class RolesConfig:
    type: str = "hungarian"  # hungarian | none (все — трекеры)
    n_trackers: int = 1
    interval: float = 0.5  # пересчёт ролей не чаще, с
    hysteresis: float = 0.15  # новое назначение принимается, если дешевле старого на эту долю
    hyp_threshold: float = 0.15  # гипотезы с весом выше порога получают хотя бы одного блокера

    def validate(self) -> list[str]:
        e = []
        if self.type not in ("hungarian", "none"):
            e.append("type: допустимо 'hungarian' или 'none'")
        if self.n_trackers < 0 or self.interval <= 0:
            e.append("n_trackers >= 0, interval > 0")
        if not 0 <= self.hysteresis < 1 or not 0 <= self.hyp_threshold <= 1:
            e.append("hysteresis в [0, 1), hyp_threshold в [0, 1]")
        return e


@dataclass
class NavConfig:
    type: str = "orca"  # apf | orca
    margins: list[float] = field(default_factory=lambda: [0.9, 0.7])  # запасы облёта для A*-подцелей, м
    safety_margin: float = 0.25  # запас при проверке прямой видимости, м
    avoid_range: float = 1.5  # отталкивание от препятствий с этой дистанции, м
    avoid_gain: float = 1.5
    replan_interval: float = 0.5  # пересчёт подцели A*, с
    aim_move_replan: float = 5.0  # или если точка прицеливания сдвинулась на столько, м
    arrive_slow_radius: float = 3.0  # замедление при подходе к точке прицеливания, м
    neighbor_range: float = 9.0  # (apf) радиус отталкивания от соседей, м
    neighbor_gain: float = 2.0  # (apf)
    swirl: float = 0.5  # (apf) тангенциальная добавка против симметричных тупиков
    orca_horizon: float = 3.0  # (orca) горизонт предвидения, с
    orca_neighbor_dist: float = 12.0  # (orca) учитывать соседей ближе, м
    orca_margin: float = 0.4  # (orca) запас к сумме радиусов, м
    orca_obstacle_horizon: float = 0.8  # (orca) горизонт для ограничения «внутрь препятствия», с

    def validate(self) -> list[str]:
        e = []
        if self.type not in ("apf", "orca"):
            e.append("type: допустимо 'apf' или 'orca'")
        if not self.margins or any(m <= 0 for m in self.margins):
            e.append("margins: непустой список положительных чисел")
        for n in (
            "avoid_range",
            "replan_interval",
            "aim_move_replan",
            "neighbor_range",
            "orca_horizon",
            "orca_neighbor_dist",
        ):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должен быть положительным")
        return e


@dataclass
class ControllerConfig:
    type: str = "idle"  # idle (рой стоит) | classic
    predictor: str = "bayes"  # bayes | cv
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    roles: RolesConfig = field(default_factory=RolesConfig)
    aim: AimConfig = field(default_factory=AimConfig)
    navigator: NavConfig = field(default_factory=NavConfig)

    def validate(self) -> list[str]:
        e = []
        if self.type not in ("idle", "classic"):
            e.append("type: допустимо 'idle' или 'classic'")
        if self.predictor not in ("bayes", "cv"):
            e.append("predictor: допустимо 'bayes' или 'cv'")
        return e


@dataclass
class SwarmConfig:
    n: int = 4
    speed_ratio: float = 0.85  # v_P / v_E
    a_max: float = 8.0
    max_turn_rate: float = 3.0
    controller: ControllerConfig = field(default_factory=ControllerConfig)

    def validate(self) -> list[str]:
        e = []
        if self.n < 0:
            e.append("n: не может быть отрицательным")
        if not 0 < self.speed_ratio <= 2:
            e.append("speed_ratio: должен быть в (0, 2]")
        return e


@dataclass
class FailureConfig:
    drone: int = 0  # индекс перехватчика
    time: float = 0.0  # с

    def validate(self) -> list[str]:
        return [] if self.time >= 0 and self.drone >= 0 else ["drone/time: должны быть >= 0"]


@dataclass
class GameConfig:
    dt: float = 0.05
    t_max: float = 120.0
    r_capture: float = 2.0
    drone_radius: float = 0.5
    failures: list[FailureConfig] = field(default_factory=list)

    def validate(self) -> list[str]:
        e = []
        for n in ("dt", "t_max", "r_capture", "drone_radius"):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должен быть положительным")
        if self.r_capture <= 2 * self.drone_radius:
            e.append("r_capture: должен быть больше 2 * drone_radius")
        return e


@dataclass
class EnvConfig:
    goals_known: bool = True  # знает ли рой список целей G1..GK

    def validate(self) -> list[str]:
        return []


@dataclass
class VizConfig:
    pixels_per_meter: float = 7.0
    fps: int = 30
    trail_len: int = 400
    show_true_goal: bool = True  # подсветить настоящую цель (для отладки)

    def validate(self) -> list[str]:
        e = []
        if self.pixels_per_meter <= 0:
            e.append("pixels_per_meter: должен быть положительным")
        if self.fps <= 0:
            e.append("fps: должен быть положительным")
        return e


@dataclass
class ObservationConfig:
    type: str = "perfect"  # perfect | noisy
    position_std: float = 1.0  # м, независимый шум каждого датчика
    dropout: float = 0.0
    delay: float = 0.0  # с, постоянная задержка доставки
    max_range: float = 200.0
    fov_deg: float = 360.0  # конус вокруг скорости дрона; в покое обзор круговой
    occlusion: bool = True
    tracker: str = "cv"  # cv | ca
    process_std: float = 1.0  # СКО ускорения (cv) / рывка (ca)
    initial_position_std: float = 10.0
    initial_velocity_std: float = 10.0

    def validate(self) -> list[str]:
        e = []
        if self.type not in ("perfect", "noisy"):
            e.append("type: допустимо 'perfect' или 'noisy'")
        if self.tracker not in ("cv", "ca"):
            e.append("tracker: допустимо 'cv' или 'ca'")
        for n in ("position_std", "delay", "process_std"):
            if getattr(self, n) < 0:
                e.append(f"{n}: должно быть >= 0")
        for n in ("max_range", "initial_position_std", "initial_velocity_std"):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должно быть > 0")
        if not 0 <= self.dropout <= 1:
            e.append("dropout: должно быть в [0, 1]")
        if not 0 < self.fov_deg <= 360:
            e.append("fov_deg: должно быть в (0, 360]")
        return e


@dataclass
class Config:
    seed: int = 0
    world: WorldConfig = field(default_factory=WorldConfig)
    evader: EvaderConfig = field(default_factory=EvaderConfig)
    swarm: SwarmConfig = field(default_factory=SwarmConfig)
    game: GameConfig = field(default_factory=GameConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    viz: VizConfig = field(default_factory=VizConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)

    def validate(self) -> list[str]:
        return []


# ---------------------------------------------------------- разбор ---------
def _type_name(tp) -> str:
    return getattr(tp, "__name__", str(tp))


def _convert(value, tp, path: str):
    origin = typing.get_origin(tp)
    if is_dataclass(tp):
        return _from_dict(tp, value, path)
    if origin in (list, typing.List):  # noqa: UP006
        if not isinstance(value, list):
            raise ConfigError(f"{path}: ожидался список, получено {value!r}")
        (arg,) = typing.get_args(tp) or (typing.Any,)
        return [_convert(v, arg, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin in (typing.Union, types.UnionType):
        for arg in typing.get_args(tp):
            if arg is type(None) and value is None:
                return None
        for arg in typing.get_args(tp):
            if arg is not type(None):
                return _convert(value, arg, path)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: ожидалось true/false, получено {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: ожидалось целое число, получено {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: ожидалось число, получено {value!r}")
        if not math.isfinite(value):
            raise ConfigError(f"{path}: ожидалось конечное число, получено {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: ожидалась строка, получено {value!r}")
        return value
    return value


def _from_dict(cls, data, path: str):
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'}: ожидался словарь, получено {data!r}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    for key in data:
        if key not in names:
            full = f"{path}.{key}" if path else key
            near = difflib.get_close_matches(str(key), names, n=1)
            hint = f" (возможно, {near[0]}?)" if near else f" (допустимо: {', '.join(sorted(names))})"
            raise ConfigError(f"{full}: неизвестное поле{hint}")
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            sub = f"{path}.{f.name}" if path else f.name
            kwargs[f.name] = _convert(data[f.name], hints[f.name], sub)
    obj = cls(**kwargs)
    errors = obj.validate() if hasattr(obj, "validate") else []
    if errors:
        prefix = f"{path}." if path else ""
        raise ConfigError("; ".join(prefix + e for e in errors))
    return obj


def config_from_dict(data: dict) -> Config:
    return _from_dict(Config, data, "")


def load_settings(cls, path: str | Path, section: str = ""):
    """Загрузить YAML по схеме; ошибки включают файл и полный путь поля."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: ошибка YAML: {exc}") from exc
    try:
        return _from_dict(cls, data or {}, section)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_config(path: str | Path) -> Config:
    return load_settings(Config, path)
