"""SwarmController = Predictor + RoleAllocator + AimStrategy + Navigator (собирается по конфигу)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..config import Config
from ..world.world import World
from .aiming import make_aim
from .navigation import Neighbor, make_navigator
from .prediction import make_predictor
from .roles import make_allocator
from .types import Prediction, Role, SwarmObs

if TYPE_CHECKING:
    from ..viz.render import Overlay


class SwarmController:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        cc = cfg.swarm.controller
        self.goals_known = cfg.env.goals_known
        self.predictor = make_predictor(cfg)
        self.allocator = make_allocator(cfg)
        self.aim_tracker = make_aim(cc.aim.tracker, cfg)
        self.aim_blocker = make_aim(cc.aim.blocker, cfg)
        self.navigator = make_navigator(cfg)
        self.roles: dict[int, Role] = {}
        self.aims = np.zeros((cfg.swarm.n, 3))
        self.prediction: Prediction | None = None

    def reset(self, world: World) -> None:
        self.world = world
        self.predictor.reset(world, list(world.goals) if self.goals_known else None)
        self.allocator.reset()
        self.navigator.reset(world)
        self.roles = {}
        self.aims = np.tile(world.pursuer_starts[:, :], (1, 1)).copy()
        self.prediction = None

    def act(self, obs: SwarmObs) -> np.ndarray:
        """Желаемые скорости всех дронов (N, 3); у выбывших — нули."""
        n = len(obs.drones)
        cmds = np.zeros((n, 3))
        idx = obs.alive_idx()
        if not idx:
            return cmds
        pred = self.predictor.update(obs.estimate, obs.t)
        self.prediction = pred
        self.roles = self.allocator.assign(obs, pred)
        for i in idx:
            role = self.roles[i]
            strat = self.aim_tracker if role.kind == "tracker" else self.aim_blocker
            aim = strat.aim(obs.drones[i], obs.estimate, pred, role)
            self.aims[i] = aim
            nbs = [Neighbor(obs.drones[j].pos, obs.drones[j].vel) for j in idx if j != i]
            cmds[i] = self.navigator.command(i, obs.drones[i], aim, nbs, obs.t)
        return cmds

    def overlay(self) -> Overlay:
        """Подсказки для визуализации: роли, точки прицеливания, гипотезы прогноза."""
        from ..viz.render import Overlay

        roles = [
            ("T" if self.roles[i].kind == "tracker" else f"B{self.roles[i].hypothesis + 1}")
            if i in self.roles
            else ""
            for i in range(len(self.aims))
        ]
        hyps = None
        if self.prediction is not None:
            p = self.prediction
            hyps = [(p.trajectories[m, : int(p.valid[m])], float(p.weights[m])) for m in range(p.n_hyp)]
        return Overlay(aim_points=self.aims, roles=roles, hypotheses=hyps)


def make_controller(cfg: Config) -> SwarmController | None:
    return SwarmController(cfg) if cfg.swarm.controller.type == "classic" else None
