"""Игровой цикл «нарушитель против перехватчиков».

Шаг игры:
    1. снимок GameState с точными состояниями всех участников;
    2. каждый контроллер по этому снимку вычисляет скорость (одновременно);
    3. скорости ограничиваются max_velocity, вертикаль обнуляется (игра 2D);
    4. внутри шага траектории линейны, поэтому моменты перехвата и прорыва
       находятся аналитически; если событие произошло, шаг укорачивается
       до момента самого раннего события;
    5. позиции интегрируются, обновляются минимальные дистанции.

Исходы:
    CAPTURE      — перехватчик на расстоянии <= capture_radius от нарушителя;
    BREAKTHROUGH — нарушитель на расстоянии <= goal_radius от цели;
    TIMEOUT      — истёк time_limit.
Если перехват и прорыв происходят в один и тот же момент, засчитывается
перехват (приоритет защиты).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike

from ..drone import Drone
from ..obstacle import Obstacle
from ..utils import limit_speed
from .controllers import Controller
from .metrics import EpisodeRecorder
from .state import INTERCEPTOR, INTRUDER, AgentState, GameState, Outcome

# допуск сравнения дистанций с порогами: равенство порогу считается событием
EPS = 1e-9


# ----------------------------------------------------------------------
# Геометрия линейного движения внутри шага
# ----------------------------------------------------------------------
def first_contact_time(
    rel_pos: ArrayLike, rel_vel: ArrayLike, radius: float, horizon: float
) -> Optional[float]:
    """Самый ранний s in [0, horizon], при котором |rel_pos + rel_vel*s| <= radius.

    None — контакта на интервале нет.
    """
    d = np.asarray(rel_pos, dtype=float)
    w = np.asarray(rel_vel, dtype=float)
    r = radius + EPS
    c = float(d @ d) - r * r
    if c <= 0.0:
        return 0.0
    a = float(w @ w)
    b = 2.0 * float(d @ w)
    if a <= 0.0 or b >= 0.0:  # стоим на месте или расходимся
        return None
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    # меньший корень в устойчивой форме (без вычитания близких чисел)
    s = 2.0 * c / (-b + math.sqrt(disc))
    return s if s <= horizon else None


def min_distance_on_segment(rel_pos: ArrayLike, rel_vel: ArrayLike, horizon: float) -> float:
    """Минимум |rel_pos + rel_vel*s| по s in [0, horizon]."""
    d = np.asarray(rel_pos, dtype=float)
    w = np.asarray(rel_vel, dtype=float)
    a = float(w @ w)
    s = 0.0 if a <= 0.0 else min(max(-float(d @ w) / a, 0.0), horizon)
    return float(np.linalg.norm(d + w * s))


# ----------------------------------------------------------------------
# Описание игры
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class GameRules:
    dt: float
    time_limit: float
    capture_radius: float
    goal_radius: float


@dataclass(frozen=True)
class AgentSpec:
    """Стартовое описание участника."""

    id: int
    start_position: Tuple[float, float, float]
    max_velocity: float
    controller: Controller


@dataclass(frozen=True)
class GameResult:
    outcome: Outcome
    end_time: float
    capture_time: Optional[float]
    captor_id: Optional[int]
    min_intruder_goal_distance: float
    min_interceptor_intruder_distance: float

    def to_dict(self, ndigits: int = 4) -> dict:
        def r(v: Optional[float]) -> Optional[float]:
            return None if v is None else round(float(v), ndigits)

        return {
            "outcome": self.outcome.value,
            "end_time": r(self.end_time),
            "capture_time": r(self.capture_time),
            "captor_id": self.captor_id,
            "min_intruder_goal_distance": r(self.min_intruder_goal_distance),
            "min_interceptor_intruder_distance": r(self.min_interceptor_intruder_distance),
        }


class InterceptionGame:
    """Игра одного нарушителя против группы перехватчиков."""

    def __init__(
        self,
        rules: GameRules,
        goal: Sequence[float],
        intruder: AgentSpec,
        interceptors: Sequence[AgentSpec],
        obstacles: Sequence[Obstacle] = (),
        name: str = "interception",
    ) -> None:
        self.rules = rules
        self.goal = np.asarray(goal, dtype=float)
        self.intruder_spec = intruder
        self.interceptor_specs = tuple(interceptors)
        self.obstacles = tuple(obstacles)
        self.name = name
        self.reset()

    # ------------------------------------------------------------------
    # Состояние
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Возврат к стартовым позициям и очистка результата."""
        self._drones: Dict[int, Drone] = {
            s.id: Drone(s.id, *s.start_position) for s in self._specs()
        }
        self.t = 0.0
        self.steps = 0
        self.outcome = Outcome.RUNNING
        self.capture_time: Optional[float] = None
        self.captor_id: Optional[int] = None

        state = self.state()
        self.min_goal_distance = state.intruder_goal_distance()
        self.min_capture_distance = state.nearest_interceptor()[1]
        self.recorder = EpisodeRecorder()

        # участники могут стартовать сразу в зоне (тестовые сценарии)
        event = self._first_event(0.0)
        if event is not None:
            self._apply_event(event[1], event[2])
        self.recorder.record(self.state())

    def _specs(self) -> Tuple[AgentSpec, ...]:
        return (self.intruder_spec,) + self.interceptor_specs

    def _agent_state(self, spec: AgentSpec, role: str) -> AgentState:
        d = self._drones[spec.id]
        return AgentState(spec.id, role, d.position, d.velocity, spec.max_velocity)

    def state(self) -> GameState:
        """Текущий неизменяемый снимок игры."""
        return GameState(
            t=self.t,
            intruder=self._agent_state(self.intruder_spec, INTRUDER),
            interceptors=tuple(
                self._agent_state(s, INTERCEPTOR) for s in self.interceptor_specs
            ),
            goal=self.goal,
            goal_radius=self.rules.goal_radius,
            capture_radius=self.rules.capture_radius,
            obstacles=self.obstacles,
            outcome=self.outcome,
        )

    @property
    def is_over(self) -> bool:
        return self.outcome.is_terminal

    # ------------------------------------------------------------------
    # Игровой цикл
    # ------------------------------------------------------------------
    def step(self) -> GameState:
        """Один шаг игры. Завершённая игра не изменяется."""
        if self.is_over:
            return self.state()

        snapshot = self.state()
        commands = {}
        for spec in self._specs():
            v = np.array(
                spec.controller.compute_velocity(snapshot.agent(spec.id), snapshot),
                dtype=float,
            )
            v[2] = 0.0  # фиксированная высота
            commands[spec.id] = limit_speed(v, spec.max_velocity)
        for agent_id, v in commands.items():
            self._drones[agent_id].velocity = v

        horizon = min(self.rules.dt, self.rules.time_limit - self.t)
        event = self._first_event(horizon)
        duration = event[0] if event is not None else horizon

        self._update_min_distances(duration)
        for d in self._drones.values():
            d.step(duration)
        self.t += duration
        self.steps += 1

        if event is not None:
            self._apply_event(event[1], event[2])
        elif self.t >= self.rules.time_limit - EPS:
            self.t = self.rules.time_limit
            self.outcome = Outcome.TIMEOUT

        self.recorder.record(self.state())
        return self.recorder.frames[-1]

    def run(self) -> dict:
        """Игра до терминального состояния; возвращает summary()."""
        while not self.is_over:
            self.step()
        return self.summary()

    def _first_event(self, horizon: float) -> Optional[Tuple[float, Outcome, Optional[int]]]:
        """Самое раннее событие на [0, horizon]: (время от начала шага, исход, captor)."""
        intruder = self._drones[self.intruder_spec.id]
        best: Optional[Tuple[float, Outcome, Optional[int]]] = None

        # перехват: ранний момент, при равенстве — меньший id
        for spec in self.interceptor_specs:
            d = self._drones[spec.id]
            s = first_contact_time(
                d.position - intruder.position,
                d.velocity - intruder.velocity,
                self.rules.capture_radius,
                horizon,
            )
            if s is not None and (best is None or (s, spec.id) < (best[0], best[2])):
                best = (s, Outcome.CAPTURE, spec.id)

        s = first_contact_time(
            intruder.position - self.goal, intruder.velocity, self.rules.goal_radius, horizon
        )
        # при одновременном перехвате и прорыве побеждает перехват
        if s is not None and (best is None or s < best[0]):
            best = (s, Outcome.BREAKTHROUGH, None)
        return best

    def _apply_event(self, outcome: Outcome, captor: Optional[int]) -> None:
        # вызывается, когда позиции и время уже доведены до момента события
        self.outcome = outcome
        if outcome is Outcome.CAPTURE:
            self.capture_time = self.t
            self.captor_id = captor

    def _update_min_distances(self, duration: float) -> None:
        """Минимумы дистанций по непрерывной траектории на [0, duration]."""
        intruder = self._drones[self.intruder_spec.id]
        self.min_goal_distance = min(
            self.min_goal_distance,
            min_distance_on_segment(intruder.position - self.goal, intruder.velocity, duration),
        )
        for spec in self.interceptor_specs:
            d = self._drones[spec.id]
            self.min_capture_distance = min(
                self.min_capture_distance,
                min_distance_on_segment(
                    d.position - intruder.position, d.velocity - intruder.velocity, duration
                ),
            )

    # ------------------------------------------------------------------
    # Результат
    # ------------------------------------------------------------------
    @property
    def result(self) -> GameResult:
        return GameResult(
            outcome=self.outcome,
            end_time=self.t,
            capture_time=self.capture_time,
            captor_id=self.captor_id,
            min_intruder_goal_distance=self.min_goal_distance,
            min_interceptor_intruder_distance=self.min_capture_distance,
        )

    def summary(self) -> dict:
        """Итоговые метрики (до завершения outcome == "RUNNING")."""
        return self.result.to_dict()
