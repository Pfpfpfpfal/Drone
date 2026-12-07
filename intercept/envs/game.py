"""Правила игры: шаг всех агентов, столкновения, исходы, точное время события."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Config, GameConfig
from ..core.dynamics import PointMassDynamics
from ..core.geometry import box_exit_fraction, first_time_within
from ..core.types import AgentState, Outcome
from ..evader.base import EvaderObs
from ..swarm.types import SwarmObs, TargetEstimate
from ..world.world import World


@dataclass
class Event:
    kind: str  # capture | breakthrough | evader_crash | pursuer_crash | pursuer_collision | failure
    t: float  # точное время события, с
    agent: int | None = None  # индекс перехватчика (None — относится к X)
    info: dict = field(default_factory=dict)


@dataclass
class StepResult:
    outcome: Outcome
    t: float  # время игры после шага (при терминальном исходе — момент события)
    events: list[Event]


def make_dynamics(cfg: Config) -> tuple[PointMassDynamics, PointMassDynamics]:
    """Динамика X и перехватчиков по конфигу. В 2.5D вертикальная скорость равна нулю."""
    d = cfg.evader.dynamics
    vz = d.vz_max if cfg.world.dimension == "3d" else 0.0
    ev = PointMassDynamics(d.v_max, d.a_max, d.max_turn_rate, vz, cfg.game.dt)
    pu = PointMassDynamics(
        d.v_max * cfg.swarm.speed_ratio,
        cfg.swarm.a_max,
        cfg.swarm.max_turn_rate,
        vz * cfg.swarm.speed_ratio,
        cfg.game.dt,
    )
    return ev, pu


class Game:
    def __init__(
        self, world: World, cfg: GameConfig, evader_dyn: PointMassDynamics, pursuer_dyn: PointMassDynamics
    ):
        self.world = world
        self.cfg = cfg
        self.evader_dyn = evader_dyn
        self.pursuer_dyn = pursuer_dyn
        self._obst = world.obstacle_set.inflated(cfg.drone_radius)
        self.perception = None
        self.reset()

    @classmethod
    def from_config(cls, world: World, cfg: Config, seed: int | None = None) -> Game:
        ev, pu = make_dynamics(cfg)
        from ..perception import Perception

        game = cls(world, cfg.game, ev, pu)
        game.perception = Perception(cfg.observation)
        game._observation_seed = cfg.seed if seed is None else seed
        game.perception.reset(
            world, np.random.default_rng(np.random.SeedSequence([game._observation_seed, 2]))
        )
        return game

    @property
    def n_pursuers(self) -> int:
        return len(self.pursuers)

    def reset(self) -> None:
        w = self.world
        self.t = 0.0
        self.outcome = Outcome.ONGOING
        self.evader = AgentState(w.evader_start.copy(), np.zeros(3))
        self.pursuers = [AgentState(p.copy(), np.zeros(3)) for p in w.pursuer_starts]
        self.capture_margin: float | None = None  # расстояние X до G в момент перехвата
        self.events: list[Event] = []
        self._pending_failures = sorted(self.cfg.failures, key=lambda f: f.time)
        if self.perception is not None:
            self.perception.reset(
                w, np.random.default_rng(np.random.SeedSequence([self._observation_seed, 2]))
            )

    def evader_obs(self) -> EvaderObs:
        alive = [p.pos.copy() for p in self.pursuers if p.alive]
        return EvaderObs(
            self.evader.pos.copy(), self.evader.vel.copy(), self.t, np.array(alive).reshape(-1, 3)
        )

    def swarm_obs(self) -> SwarmObs:
        """Общая оценка X после слияния наблюдений всех живых дронов."""
        est = TargetEstimate(self.evader.pos.copy(), self.evader.vel.copy(), self.t)
        if self.perception is not None:
            est = self.perception.estimate(self.evader, self.pursuers, self.t)
        return SwarmObs(self.t, [p for p in self.pursuers], est)

    def alive_mask(self) -> np.ndarray:
        return np.array([p.alive for p in self.pursuers], bool)

    # ------------------------------------------------------------------
    def step(self, evader_cmd, pursuer_cmds) -> StepResult:
        """Один шаг dt. Команды — желаемые скорости (3,) и (N, 3)."""
        if self.outcome.done:
            raise RuntimeError("эпизод уже завершён")
        cfg, w = self.cfg, self.world
        dt, t0 = cfg.dt, self.t
        events: list[Event] = []

        # отказы по расписанию (дрон просто пропадает)
        while self._pending_failures and self._pending_failures[0].time <= t0 + 1e-9:
            f = self._pending_failures.pop(0)
            if f.drone < len(self.pursuers) and self.pursuers[f.drone].alive:
                self.pursuers[f.drone].alive = False
                events.append(Event("failure", t0, f.drone))

        pursuer_cmds = np.asarray(pursuer_cmds, float).reshape(-1, 3)
        old_e = self.evader
        new_e = self.evader_dyn.step(old_e, evader_cmd)
        old_p = self.pursuers
        new_p = [self.pursuer_dyn.step(p, pursuer_cmds[i]) if p.alive else p for i, p in enumerate(old_p)]
        alive0 = [p.alive for p in old_p]

        lo = np.full(3, cfg.drone_radius)
        hi = w.size - cfg.drone_radius

        def own_hazard(a: AgentState, b: AgentState) -> tuple[float, str] | None:
            s_obs = self._obst.segment_hit(a.pos, b.pos)
            s_box = box_exit_fraction(a.pos, b.pos, lo, hi)
            cands = [(s, k) for s, k in ((s_obs, "obstacle"), (s_box, "bounds")) if s is not None]
            return min(cands) if cands else None

        # --- собственные опасности перехватчиков (препятствия, граница)
        death: dict[int, tuple[float, str]] = {}
        for i, (a, b) in enumerate(zip(old_p, new_p, strict=True)):
            if alive0[i]:
                h = own_hazard(a, b)
                if h:
                    death[i] = h
        # --- столкновения перехватчиков друг с другом
        dmin = 2 * cfg.drone_radius
        idx = [i for i in range(len(old_p)) if alive0[i]]
        for ii, i in enumerate(idx):
            for j in idx[ii + 1 :]:
                s = first_time_within(old_p[i].pos - old_p[j].pos, new_p[i].pos - new_p[j].pos, dmin)
                if s is None:
                    continue
                if s < death.get(i, (2.0,))[0] and s < death.get(j, (2.0,))[0]:
                    death[i] = death[j] = (s, "collision")
        # --- X: препятствия / граница
        e_haz = own_hazard(old_e, new_e)

        # --- терминальные события X
        terminal: list[tuple[float, int, str, int | None]] = []  # (s, приоритет, вид, агент)
        if e_haz:
            terminal.append((e_haz[0], 0, "evader_crash", None))
        g = w.true_goal
        s = first_time_within(old_e.pos - g.pos, new_e.pos - g.pos, g.radius)
        if s is not None:
            terminal.append((s, 2, "breakthrough", None))
        for i in idx:
            s = first_time_within(old_e.pos - old_p[i].pos, new_e.pos - new_p[i].pos, cfg.r_capture)
            if s is not None and s < death.get(i, (2.0,))[0]:
                terminal.append((s, 1, "capture", i))
        terminal.sort()
        s_end = terminal[0][0] if terminal else None

        # --- применяем смерти перехватчиков, случившиеся до конца шага / терминального события
        for i, (s, kind) in sorted(death.items(), key=lambda kv: kv[1][0]):
            if s_end is not None and s > s_end:
                continue
            old_p[i].alive = False
            new_p[i] = AgentState(old_p[i].pos + (new_p[i].pos - old_p[i].pos) * s, np.zeros(3), False)
            events.append(
                Event(
                    "pursuer_collision" if kind == "collision" else "pursuer_crash",
                    t0 + s * dt,
                    i,
                    {"cause": kind},
                )
            )
        self.pursuers = new_p

        if terminal:
            s, _, kind, agent = terminal[0]
            t_ev = t0 + s * dt
            self.evader = AgentState(old_e.pos + (new_e.pos - old_e.pos) * s, new_e.vel)
            for i, p in enumerate(self.pursuers):
                if p.alive:
                    p.pos = old_p[i].pos + (p.pos - old_p[i].pos) * s
            self.t = t_ev
            ev = Event(kind, t_ev, agent)
            if kind == "capture":
                self.capture_margin = float(np.linalg.norm(self.evader.pos - g.pos))
                ev.info["margin"] = self.capture_margin
            events.append(ev)
            self.outcome = {
                "capture": Outcome.CAPTURE,
                "breakthrough": Outcome.BREAKTHROUGH,
                "evader_crash": Outcome.CRASH,
            }[kind]
        else:
            self.evader = new_e
            self.t = t0 + dt
            if self.t >= cfg.t_max - 1e-9:
                self.outcome = Outcome.TIMEOUT
        self.events.extend(events)
        return StepResult(self.outcome, self.t, events)
