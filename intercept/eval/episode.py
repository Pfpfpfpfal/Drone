"""Единый headless-прогон и журнал эпизода; время симуляции отдельно от wall time."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from ..config import Config
from ..envs.game import Game
from ..evader import make_evader
from ..swarm import make_controller
from ..swarm.prediction import prediction_errors
from ..world.generator import generate_world
from ..world.world import World


@dataclass
class EpisodeResult:
    summary: dict
    rows: list[dict]
    world: World

    def save(self, directory: str | Path) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(self.summary, indent=2, allow_nan=False) + "\n")
        (out / "world.json").write_text(json.dumps(self.world.to_dict(), indent=2) + "\n")
        with (out / "trajectory.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)


class EpisodeRecorder:
    def __init__(
        self,
        cfg: Config,
        seed: int,
        world: World,
        prediction_interval: float = 0.5,
        metric_horizon: float = 3.0,
        confidence_threshold: float = 0.8,
    ):
        self.cfg, self.seed, self.world = cfg, seed, world
        self.interval, self.horizon = prediction_interval, metric_horizon
        self.threshold = confidence_threshold
        self.rows: list[dict] = []
        self.forecasts = []
        self.step_seconds = []
        self.next_prediction = 0.0
        self.confident_at = None

    def record(self, game: Game, obs, prediction=None) -> None:
        e, est = game.evader, obs.estimate
        row = {"t": game.t, "visible": int(est.visible)}
        for prefix, pos, vel in [("evader", e.pos, e.vel), ("estimate", est.pos, est.vel)]:
            row.update({f"{prefix}_{axis}": float(pos[j]) for j, axis in enumerate("xyz")})
            row.update({f"{prefix}_v{axis}": float(vel[j]) for j, axis in enumerate("xyz")})
        for i, p in enumerate(game.pursuers):
            row[f"p{i}_alive"] = int(p.alive)
            row.update({f"p{i}_{axis}": float(p.pos[j]) for j, axis in enumerate("xyz")})
            row.update({f"p{i}_v{axis}": float(p.vel[j]) for j, axis in enumerate("xyz")})
        for k in range(self.world.n_goals):
            row[f"goal_prob_{k}"] = (
                float(prediction.goal_probs[k])
                if prediction is not None and prediction.goal_probs is not None
                else None
            )
        self.rows.append(row)
        if prediction is not None:
            if (
                prediction.goal_probs is not None
                and prediction.goal_probs[self.world.goal_true] > self.threshold
            ):
                if self.confident_at is None:
                    self.confident_at = game.t
            if game.t + 1e-9 >= self.next_prediction:
                self.forecasts.append((game.t, copy.deepcopy(prediction)))
                self.next_prediction = game.t + self.interval

    def finish(self, game: Game) -> EpisodeResult:
        ts = np.array([r["t"] for r in self.rows])
        truth = np.array([[r[f"evader_{a}"] for a in "xyz"] for r in self.rows])
        errors = []
        for t, pred in self.forecasts:
            n = min(int(self.horizon / pred.dt) + 1, pred.trajectories.shape[1], int(min(pred.valid)))
            # Только полностью доступное будущее; терминальный хвост не даёт ложный нулевой ADE.
            if n < 2 or t + (n - 1) * pred.dt > ts[-1] + 1e-9:
                continue
            future_t = t + np.arange(n) * pred.dt
            future = np.column_stack([np.interp(future_t, ts, truth[:, j]) for j in range(3)])
            errors.append(prediction_errors(pred, future, self.horizon))
        collisions = [
            e for e in game.events if e.kind in ("evader_crash", "pursuer_crash", "pursuer_collision")
        ]
        visible = np.array([r["visible"] for r in self.rows], bool)
        lost = float(np.diff(ts)[~visible[:-1]].sum())
        durations = np.diff(ts)
        longest, run = 0.0, 0.0
        for dt, seen in zip(durations, visible[:-1], strict=True):
            run = 0.0 if seen else run + dt
            longest = max(longest, run)
        summary = {
            "seed": self.seed,
            "map_seed": self.world.seed,
            "outcome": game.outcome.value,
            "time": game.t,
            "capture_margin": game.capture_margin,
            "collisions": len(collisions),
            "collided_agents": len({e.agent for e in collisions}),
            "lost_time": lost,
            "longest_loss": longest,
            "confident_at": self.confident_at,
            "confidence_threshold": self.threshold,
            "prediction_horizon": self.horizon,
            "prediction_samples": len(errors),
            **{
                k: float(np.mean([e[k] for e in errors])) if errors else None
                for k in ("ade_top1", "fde_top1", "min_ade", "min_fde")
            },
            "step_seconds_mean": float(np.mean(self.step_seconds)) if self.step_seconds else None,
            "step_seconds_p95": float(np.quantile(self.step_seconds, 0.95)) if self.step_seconds else None,
            "steps": len(self.step_seconds),
            "config": asdict(self.cfg),
            "events": [asdict(e) for e in game.events],
        }
        return EpisodeResult(summary, self.rows, self.world)


def run_episode(
    cfg: Config,
    seed: int,
    output: str | Path | None = None,
    world: World | None = None,
    prediction_interval: float = 0.5,
    metric_horizon: float = 3.0,
    confidence_threshold: float = 0.8,
    collect_predictions: bool = True,
) -> EpisodeResult:
    cfg = copy.deepcopy(cfg)
    cfg.seed = seed
    world = world or generate_world(cfg.world, cfg.swarm.n, np.random.default_rng(seed), seed)
    game = Game.from_config(world, cfg)
    evader = make_evader(cfg)
    evader.reset(world, None, np.random.default_rng(np.random.SeedSequence([seed, 1])))
    controller = make_controller(cfg)
    if controller:
        controller.reset(world)
    recorder = EpisodeRecorder(cfg, seed, world, prediction_interval, metric_horizon, confidence_threshold)
    idle = np.zeros((game.n_pursuers, 3))
    while not game.outcome.done:
        start = perf_counter()
        obs = game.swarm_obs()
        cmds = controller.act(obs) if controller else idle
        pred = controller.prediction if controller and collect_predictions else None
        evader_cmd = evader.act(game.evader_obs())
        command_seconds = perf_counter() - start
        recorder.record(game, obs, pred)
        start = perf_counter()
        game.step(evader_cmd, cmds)
        recorder.step_seconds.append(command_seconds + perf_counter() - start)
    recorder.record(game, game.swarm_obs())
    result = recorder.finish(game)
    if output is not None:
        result.save(output)
        (Path(output) / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), allow_unicode=True))
    return result
