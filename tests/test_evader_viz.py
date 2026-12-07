import numpy as np

from intercept.config import Config
from intercept.envs.fast_env import FastEnv
from intercept.envs.game import Game
from intercept.viz.record import VideoRecorder
from intercept.viz.render import Overlay, Renderer, Trails
from intercept.world.generator import generate_world


def test_renderer_frame_and_video(tmp_path):
    cfg = Config()
    cfg.swarm.n = 3
    w = generate_world(cfg.world, 3, np.random.default_rng(0), 0)
    g = Game.from_config(w, cfg)
    r = Renderer(w, cfg.viz)
    tr = Trails(50)
    ov = Overlay(
        aim_points=w.pursuer_starts + 5,
        roles=["T", "B", "B"],
        hypotheses=[(np.array([w.evader_start, w.goals[0].pos]), 0.7)],
    )
    with VideoRecorder(tmp_path / "a.mp4", 10) as rec:
        for _ in range(5):
            g.step(np.array([5.0, 0, 0]), np.zeros((3, 3)))
            tr.push(g)
            f = r.frame(g, tr, ov)
            assert f.shape == (r.h, r.w, 3) and f.dtype == np.uint8
            rec.add(f)
    assert (tmp_path / "a.mp4").stat().st_size > 0


def test_env_render_rgb_array():
    cfg = Config()
    cfg.swarm.n = 2
    env = FastEnv(cfg, render_mode="rgb_array")
    env.reset(seed=0)
    assert env.render().ndim == 3
