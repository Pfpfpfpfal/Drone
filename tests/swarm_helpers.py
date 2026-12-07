"""Общие функции для тестов роя."""

from __future__ import annotations

import numpy as np

from intercept.config import Config
from intercept.core.types import Outcome
from intercept.envs.game import Game
from intercept.evader import make_evader
from intercept.swarm import make_controller
from intercept.world.generator import generate_world


def swarm_cfg(
    n=4,
    density=0.0,
    predictor="bayes",
    tracker="lead",
    blocker="apollonius",
    nav="orca",
    roles="hungarian",
    n_trackers=1,
    ratio=0.85,
    evader="direct",
    ideal=False,
) -> Config:
    cfg = Config()
    cfg.world.density = density
    cfg.swarm.n = n
    cfg.swarm.speed_ratio = ratio
    cfg.evader.policy = evader
    c = cfg.swarm.controller
    c.type, c.predictor = "classic", predictor
    c.aim.tracker, c.aim.blocker = tracker, blocker
    c.navigator.type = nav
    c.roles.type, c.roles.n_trackers = roles, n_trackers
    if ideal:  # мгновенные манёвры — для сверки с теорией
        cfg.evader.dynamics.a_max = cfg.swarm.a_max = 1000.0
        cfg.evader.dynamics.max_turn_rate = cfg.swarm.max_turn_rate = 100.0
    return cfg


def run_episode(cfg: Config, seed: int, world=None, record=False):
    w = world or generate_world(cfg.world, cfg.swarm.n, np.random.default_rng(seed), seed)
    g = Game.from_config(w, cfg)
    ev = make_evader(cfg)
    ev.reset(w, None, np.random.default_rng(seed + 1))
    ctrl = make_controller(cfg)
    ctrl.reset(w)
    log = []
    while not g.outcome.done:
        cmds = ctrl.act(g.swarm_obs())
        g.step(ev.act(g.evader_obs()), cmds)
        if record:
            log.append((g.t, g.evader.pos.copy(), ctrl.prediction, dict(ctrl.roles)))
    return g, ctrl, log


def capture_rate(cfg: Config, seeds) -> float:
    return float(np.mean([run_episode(cfg, s)[0].outcome is Outcome.CAPTURE for s in seeds]))
