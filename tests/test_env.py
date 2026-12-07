import numpy as np
from pettingzoo.test import parallel_api_test

from intercept.config import Config
from intercept.envs.fast_env import FastEnv


def small_cfg(**world):
    cfg = Config()
    cfg.swarm.n = 3
    cfg.game.t_max = 5.0
    for k, v in world.items():
        setattr(cfg.world, k, v)
    return cfg


def test_parallel_api():
    parallel_api_test(FastEnv(small_cfg()), num_cycles=200)


def test_goals_hidden_when_unknown():
    cfg = small_cfg()
    cfg.env.goals_known = False
    env = FastEnv(cfg)
    obs, _ = env.reset(seed=0)
    k = cfg.world.n_goals
    assert np.all(obs["p0"][-3 * k :] == 0)
    cfg.env.goals_known = True
    obs, _ = FastEnv(cfg).reset(seed=0)
    assert np.any(obs["p0"][-3 * k :] != 0)


def test_reproducible_by_seed():
    a, _ = FastEnv(small_cfg()).reset(seed=5)
    b, _ = FastEnv(small_cfg()).reset(seed=5)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_timeout_truncates_all():
    env = FastEnv(small_cfg())
    env.reset(seed=1)
    zero = {a: np.zeros(3, np.float32) for a in env.agents}
    for _ in range(200):
        obs, rew, term, trunc, info = env.step(zero)
        if not env.agents:
            break
    assert all(trunc.values()) and info["evader"]["outcome"] == "timeout"
