"""Быстрая среда PettingZoo ParallelEnv: агенты `evader`, `p0 … pN-1`.

Действие любого агента — желаемая скорость в долях максимума: Box(-1, 1, (3,)).
В 2.5D вертикальная составляющая игнорируется (vz_max = 0).

Награды (разреженные): прорыв X: X +1, рой -1; перехват и авария X: X -1, рой +1
(авария самого перехватчика: -0.5 ему); тайм-аут: 0 всем.
"""

from __future__ import annotations

import functools

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from ..config import Config
from ..core.types import Outcome
from ..world.generator import generate_world
from .game import Game

EVADER = "evader"


class FastEnv(ParallelEnv):
    metadata = {"name": "intercept_fast_v0", "render_modes": ["rgb_array"], "is_parallelizable": True}

    def __init__(self, cfg: Config, render_mode: str | None = None):
        super().__init__()
        self.cfg = cfg
        self.render_mode = render_mode
        self.n = cfg.swarm.n
        self.k = cfg.world.n_goals
        self.possible_agents = [EVADER] + [f"p{i}" for i in range(self.n)]
        self.agents: list[str] = []
        self._rng = np.random.default_rng()
        self.world = None
        self.game: Game | None = None
        self._renderer = None
        self._trails = None
        d = cfg.evader.dynamics
        self._v_e = d.v_max
        self._v_p = d.v_max * cfg.swarm.speed_ratio
        self._size = np.array(cfg.world.size, float)
        self._alive_at_start: list[bool] = []

    # ---------- пространства ----------
    @functools.cache  # noqa: B019
    def observation_space(self, agent: str) -> spaces.Space:
        if agent == EVADER:
            dim = 3 + 3 + 3 + 3 * self.n + self.n
        else:
            dim = 3 + 3 + 3 + 3 + 3 * (self.n - 1) + (self.n - 1) + 3 * self.k
        return spaces.Box(-np.inf, np.inf, (dim,), np.float32)

    @functools.cache  # noqa: B019
    def action_space(self, agent: str) -> spaces.Space:
        return spaces.Box(-1.0, 1.0, (3,), np.float32)

    # ---------- наблюдения ----------
    def _obs(self, agent: str) -> np.ndarray:
        g, w, sz = self.game, self.world, self._size
        e = g.evader
        if agent == EVADER:
            rel = np.zeros((self.n, 3))
            alive = np.zeros(self.n)
            for i, p in enumerate(g.pursuers):
                if p.alive:
                    rel[i] = (p.pos - e.pos) / sz
                    alive[i] = 1.0
            o = [e.pos / sz, e.vel / self._v_e, (w.true_goal.pos - e.pos) / sz, rel.ravel(), alive]
        else:
            i = int(agent[1:])
            me = g.pursuers[i]
            estimate = g.swarm_obs().estimate
            others = [j for j in range(self.n) if j != i]
            rel = np.zeros((self.n - 1, 3))
            alive = np.zeros(self.n - 1)
            for r, j in enumerate(others):
                if g.pursuers[j].alive:
                    rel[r] = (g.pursuers[j].pos - me.pos) / sz
                    alive[r] = 1.0
            goals = np.zeros((self.k, 3))
            if self.cfg.env.goals_known:
                goals = np.array([(gl.pos - me.pos) / sz for gl in w.goals])
            o = [
                me.pos / sz,
                me.vel / self._v_p,
                (estimate.pos - me.pos) / sz,
                estimate.vel / self._v_e,
                rel.ravel(),
                alive,
                goals.ravel(),
            ]
        return np.concatenate(o).astype(np.float32)

    # ---------- API ----------
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        sub = int(self._rng.integers(2**31))
        self.world = generate_world(self.cfg.world, self.n, np.random.default_rng(sub), sub)
        self.game = Game.from_config(self.world, self.cfg, seed=sub)
        self.agents = list(self.possible_agents)
        self._trails = None
        obs = {a: self._obs(a) for a in self.agents}
        return obs, {a: {} for a in self.agents}

    def step(self, actions: dict[str, np.ndarray]):
        g = self.game
        e_act = np.clip(actions.get(EVADER, np.zeros(3)), -1, 1) * self._v_e
        p_cmd = np.zeros((self.n, 3))
        for i in range(self.n):
            a = actions.get(f"p{i}")
            if a is not None:
                p_cmd[i] = np.clip(a, -1, 1) * self._v_p
        alive_before = g.alive_mask()
        res = g.step(e_act, p_cmd)

        out = res.outcome
        rew = {a: 0.0 for a in self.agents}
        if out is Outcome.BREAKTHROUGH:
            rew = {a: (1.0 if a == EVADER else -1.0) for a in self.agents}
        elif out in (Outcome.CAPTURE, Outcome.CRASH):
            rew = {a: (-1.0 if a == EVADER else 1.0) for a in self.agents}
        for ev in res.events:
            if ev.kind in ("pursuer_crash", "pursuer_collision"):
                rew[f"p{ev.agent}"] = rew.get(f"p{ev.agent}", 0.0) - 0.5

        done = out.done
        timeout = out is Outcome.TIMEOUT
        alive_now = g.alive_mask()
        term, trunc = {}, {}
        for a in self.agents:
            died = a != EVADER and alive_before[int(a[1:])] and not alive_now[int(a[1:])]
            dead_earlier = a != EVADER and not alive_before[int(a[1:])]
            term[a] = bool(done and not timeout) or died or dead_earlier
            trunc[a] = bool(timeout)
        obs = {a: self._obs(a) for a in self.agents}
        infos = {a: {} for a in self.agents}
        if done:
            for a in self.agents:
                infos[a] = {"outcome": out.value, "t": res.t, "capture_margin": g.capture_margin}
        self.agents = [a for a in self.agents if not (term[a] or trunc[a])]
        return obs, rew, term, trunc, infos

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        from ..viz.render import Renderer, Trails

        if self._renderer is None or self._renderer.world is not self.world:
            self._renderer = Renderer(self.world, self.cfg.viz)
            self._trails = Trails(self.cfg.viz.trail_len)
        self._trails.push(self.game)
        return self._renderer.frame(self.game, self._trails)

    def close(self):
        self._renderer = None
