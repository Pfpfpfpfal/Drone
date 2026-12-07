"""Запуск одного эпизода: окно, видео, png.

uv run python scripts/play.py --config configs/demo.yaml
uv run python scripts/play.py --config configs/demo.yaml --headless --video out/demo.mp4 --png out/demo.png
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--headless", action="store_true", help="без окна")
    ap.add_argument("--video", default=None, help="путь к mp4/gif")
    ap.add_argument("--show-path", action="store_true", help="рисовать запланированный путь X")
    ap.add_argument("--output", help="каталог summary.json + trajectory.csv")
    ap.add_argument("--png", default=None, help="итоговый график траекторий")
    args = ap.parse_args()
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    from intercept.config import ConfigError, load_config
    from intercept.envs.game import Game
    from intercept.evader import make_evader
    from intercept.eval.episode import EpisodeRecorder
    from intercept.swarm import make_controller
    from intercept.viz.live import LiveViewer
    from intercept.viz.plot import plot_episode
    from intercept.viz.record import VideoRecorder
    from intercept.viz.render import Overlay, Renderer, Trails
    from intercept.world.generator import generate_world

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        sys.exit(f"Ошибка конфига: {exc}")
    seed = cfg.seed if args.seed is None else args.seed
    cfg.seed = seed
    world = generate_world(cfg.world, cfg.swarm.n, np.random.default_rng(seed), seed)
    game = Game.from_config(world, cfg)
    evader = make_evader(cfg)
    evader.reset(world, None, np.random.default_rng(np.random.SeedSequence([seed, 1])))
    controller = make_controller(cfg)
    if controller:
        controller.reset(world)

    metrics = EpisodeRecorder(cfg, seed, world) if args.output else None

    dt = cfg.game.dt
    skip = max(1, round(1.0 / (cfg.viz.fps * dt)))
    fps = 1.0 / (dt * skip)
    renderer = Renderer(world, cfg.viz)
    trails = Trails(cfg.viz.trail_len)
    full = Trails(None)
    viewer = None if args.headless else LiveViewer(renderer, fps)
    rec = VideoRecorder(args.video, fps) if args.video else None

    step, running = 0, True
    idle = np.zeros((game.n_pursuers, 3))  # swarm.controller.type: idle — рой стоит
    while running and not game.outcome.done:
        start = perf_counter()
        obs = game.swarm_obs()
        cmds = controller.act(obs) if controller else idle
        evader_cmd = evader.act(game.evader_obs())
        command_seconds = perf_counter() - start
        if metrics:
            metrics.record(game, obs, controller.prediction if controller else None)
        start = perf_counter()
        game.step(evader_cmd, cmds)
        if metrics:
            metrics.step_seconds.append(command_seconds + perf_counter() - start)
        trails.push(game)
        full.push(game)
        step += 1
        if step % skip == 0 or game.outcome.done:
            overlay = controller.overlay() if controller else Overlay()
            if args.show_path:
                overlay.evader_path = evader.path
            if rec:
                rec.add(renderer.frame(game, trails, overlay))
            if viewer:
                running = viewer.show(game, trails, overlay)
    if metrics:
        metrics.record(game, game.swarm_obs())
        metrics.finish(game).save(args.output)
        (Path(args.output) / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), allow_unicode=True))
    if viewer and running:  # показать финальный кадр до закрытия окна
        for _ in range(int(fps * 2)):
            if not viewer.show(game, trails):
                break
    if rec:
        rec.close()
    if viewer:
        viewer.close()
    if args.png:
        plot_episode(world, full, args.png, f"seed={seed}: {game.outcome.value}, t={game.t:.1f} с")
    print(f"исход: {game.outcome.value}, время: {game.t:.2f} с")


if __name__ == "__main__":
    main()
