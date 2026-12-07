import numpy as np
import pytest

from intercept.config import Config
from intercept.core.types import Goal, Outcome
from intercept.envs.game import Game
from intercept.evader import make_evader
from intercept.world.generator import generate_world
from intercept.world.grid import OccupancyGrid
from intercept.world.world import World


def make_cfg(policy="direct", density=0.1, n=0, **ev):
    cfg = Config()
    cfg.swarm.n = n
    cfg.world.density = density
    cfg.evader.policy = policy
    for k, v in ev.items():
        setattr(cfg.evader, k, v)
    return cfg


def fly(cfg, seed, world=None, idle_pursuers=True):
    w = world or generate_world(cfg.world, cfg.swarm.n, np.random.default_rng(seed), seed)
    g = Game.from_config(w, cfg)
    ev = make_evader(cfg)
    ev.reset(w, None, np.random.default_rng(seed + 1))
    idle = np.zeros((g.n_pursuers, 3))
    traj = [g.evader.pos.copy()]
    while not g.outcome.done:
        g.step(ev.act(g.evader_obs()), idle)
        traj.append(g.evader.pos.copy())
    return g, ev, np.array(traj)


def success_rate(cfg, n):
    return sum(fly(cfg, s)[0].outcome is Outcome.BREAKTHROUGH for s in range(n)) / n


# ----------------------------------------------------------------- Б1
@pytest.mark.parametrize("density,n,need", [(0.0, 20, 0.99), (0.1, 100, 0.99), (0.25, 25, 0.9)])
@pytest.mark.slow
def test_direct_reaches_goal(density, n, need):
    assert success_rate(make_cfg("direct", density), n) >= need


# ----------------------------------------------------------------- Б2
def bayes_p_true(world, traj, dt, beta=0.4):
    """Упрощённый байесовский прогноз (до блока В): P(Gk) ~ exp(-beta * лишняя стоимость пути)."""
    grid = OccupancyGrid.from_world(world, 0.5, 0.7)
    start = traj[0, :2]
    d0 = [grid.cost_to_go(g.pos[:2], start) for g in world.goals]
    sofar = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1))])
    out = []
    for i in range(0, len(traj), 4):
        extra = np.array(
            [sofar[i] + grid.cost_to_go(g.pos[:2], traj[i, :2]) - d0[k] for k, g in enumerate(world.goals)]
        )
        w = np.exp(-beta * (extra - extra.min()))
        out.append(w[world.goal_true] / w.sum())
    return np.array(out)


def time_to_confident(p, dt, thr=0.8):
    """Доля полёта, к которой P(G_true) впервые превысила порог и осталась выше."""
    below = np.nonzero(p <= thr)[0]
    return 1.0 if len(below) and below[-1] == len(p) - 1 else (below[-1] + 1) / len(p) if len(below) else 0.0


@pytest.mark.parametrize("mode", ["fraction", "ambiguity"])
@pytest.mark.slow
def test_deceptive_reaches_goal_and_delays_guess(mode):
    cfg_d = make_cfg("deceptive", 0.1)
    cfg_d.evader.deceptive.mode = mode
    cfg_s = make_cfg("direct", 0.1)
    td, ts, ok = [], [], 0
    for seed in range(15):
        g, ev, traj = fly(cfg_d, seed)
        ok += g.outcome is Outcome.BREAKTHROUGH
        assert ev.fake_goal_index != g.world.goal_true
        td.append(time_to_confident(bayes_p_true(g.world, traj, 0.05), 0.05))
        g2, _, traj2 = fly(cfg_s, seed)
        ts.append(time_to_confident(bayes_p_true(g2.world, traj2, 0.05), 0.05))
    assert ok >= 14
    assert np.mean(td) > np.mean(ts) + 0.1, (np.mean(td), np.mean(ts))


def test_deceptive_first_flies_towards_fake_goal():
    cfg = make_cfg("deceptive", 0.0)
    w = generate_world(cfg.world, 0, np.random.default_rng(3), 3)
    ev = make_evader(cfg)
    ev.reset(w, None, np.random.default_rng(4))
    fake = w.goals[ev.fake_goal_index].pos[:2]
    p0 = ev.path[0, :2]
    # первый участок пути направлен ближе к ложной цели, чем к настоящей
    step = ev.path[1, :2] - p0
    to_fake, to_true = fake - p0, w.true_goal.pos[:2] - p0
    cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))  # noqa: E731
    assert cos(step, to_fake) > cos(step, to_true)
    # путь проходит через точку разворота и заканчивается в настоящей цели
    assert np.min(np.linalg.norm(ev.path[:, :2] - ev.turn_point, axis=1)) < 1e-6
    assert np.linalg.norm(ev.path[-1, :2] - w.true_goal.pos[:2]) < 1.0


def test_ambiguity_mode_respects_detour_budget():
    cfg = make_cfg("deceptive", 0.0)
    cfg.evader.deceptive.mode = "ambiguity"
    cfg.evader.deceptive.detour_budget = 0.2
    for seed in range(5):
        w = generate_world(cfg.world, 0, np.random.default_rng(seed), seed)
        ev = make_evader(cfg)
        ev.reset(w, None, np.random.default_rng(seed))
        direct = np.linalg.norm(w.true_goal.pos[:2] - w.evader_start[:2])
        length = np.linalg.norm(np.diff(ev.path[:, :2], axis=0), axis=1).sum()
        assert length <= direct * (1 + 0.2) * 1.08  # запас на сетку


# ----------------------------------------------------------------- Б3
def wall_world(cfg, ys):
    return World(
        size=np.array(cfg.world.size, float),
        obstacles=[],
        goals=[Goal(np.array([90.0, 50.0, 10.0]), 3.0)],
        goal_true=0,
        evader_start=np.array([10.0, 50.0, 10.0]),
        pursuer_starts=np.array([[50.0, y, 10.0] for y in ys]),
        flight_z=10.0,
    )


def test_evasive_goes_around_static_barrier_direct_does_not():
    ys = [30, 40, 50, 60, 70]  # зоны ухода перекрывают коридор y in [25, 75]; обход есть сверху/снизу
    cfg_d = make_cfg("direct", 0.0, n=len(ys))
    cfg_e = make_cfg("evasive", 0.0, n=len(ys))
    w = wall_world(cfg_d, ys)
    assert fly(cfg_d, 0, world=wall_world(cfg_d, ys))[0].outcome is Outcome.CAPTURE
    g, ev, _ = fly(cfg_e, 0, world=w)
    assert g.outcome is Outcome.BREAKTHROUGH
    assert ev.replans >= 1


def test_evasive_ignores_pursuers_behind():
    cfg = make_cfg("evasive", 0.0, n=1)
    w = wall_world(cfg, [50])
    w.pursuer_starts = np.array([[5.0, 50.0, 10.0]])  # позади старта X
    g, ev, _ = fly(cfg, 0, world=w)
    assert g.outcome is Outcome.BREAKTHROUGH and ev.replans == 0


# ----------------------------------------------------------------- Б4
def test_style_randomization_ranges_and_reproducibility():
    cfg = make_cfg("direct", 0.0)
    cfg.evader.style_randomization.enabled = True
    w = generate_world(cfg.world, 0, np.random.default_rng(0), 0)
    sc = cfg.evader.style_randomization
    styles = []
    for k in range(20):
        ev = make_evader(cfg)
        ev.reset(w, None, np.random.default_rng(k))
        s = ev.style
        assert sc.speed_frac[0] <= s.speed <= sc.speed_frac[1]
        assert sc.lookahead[0] <= s.lookahead <= sc.lookahead[1]
        assert sc.heading_noise[0] <= s.heading_noise <= sc.heading_noise[1]
        styles.append((s.speed, s.lookahead))
    assert len(set(styles)) == 20

    a = fly(cfg, 7)[2]
    b = fly(cfg, 7)[2]
    assert a.shape == b.shape and np.allclose(a, b)  # тот же seed — та же траектория
    assert fly(cfg, 8)[2].shape != a.shape or not np.allclose(fly(cfg, 8)[2], a)


def test_style_disabled_is_deterministic_default():
    cfg = make_cfg("direct", 0.0)
    w = generate_world(cfg.world, 0, np.random.default_rng(0), 0)
    ev = make_evader(cfg)
    ev.reset(w, None, np.random.default_rng(1))
    assert (ev.style.speed, ev.style.lookahead, ev.style.heading_noise) == (1.0, cfg.evader.lookahead, 0.0)


@pytest.mark.slow
def test_styled_evader_still_safe():
    cfg = make_cfg("direct", 0.1)
    cfg.evader.style_randomization.enabled = True
    assert success_rate(cfg, 40) >= 0.95
