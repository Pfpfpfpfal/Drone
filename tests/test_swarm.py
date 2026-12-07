import numpy as np
import pytest
from swarm_helpers import capture_rate, run_episode, swarm_cfg

from intercept.config import Config
from intercept.core.types import AgentState, Goal, Outcome
from intercept.swarm.aiming import intercept_point, make_aim
from intercept.swarm.prediction import make_predictor, prediction_errors
from intercept.swarm.roles import HungarianRoleAllocator
from intercept.swarm.theory import theory_intercept
from intercept.swarm.types import Prediction, Role, SwarmObs, TargetEstimate
from intercept.world.generator import generate_world
from intercept.world.world import World


# ------------------------------------------------------------------ В3: прогноз
def test_bayes_probability_of_true_goal_grows_for_direct_evader():
    from intercept.envs.game import Game
    from intercept.evader import make_evader

    cfg = swarm_cfg(n=0, density=0.1, predictor="bayes")
    mids, ends = [], []
    for seed in range(8):
        w = generate_world(cfg.world, 0, np.random.default_rng(seed), seed)
        g = Game.from_config(w, cfg)
        ev = make_evader(cfg)
        ev.reset(w, None, np.random.default_rng(seed + 1))
        pred = make_predictor(cfg)
        pred.reset(w, list(w.goals))
        p = []
        while not g.outcome.done:
            g.step(ev.act(g.evader_obs()), np.zeros((0, 3)))
            p.append(pred.update(g.swarm_obs().estimate, g.t).goal_probs[w.goal_true])
        mids.append(p[len(p) // 2])
        ends.append(p[-1])
    assert np.mean(mids) > 1 / 3 + 0.15  # заметно выше равномерного 1/K уже к середине полёта
    assert np.mean(ends) > 0.9  # и стремится к 1


def test_cv_and_bayes_predictions_are_well_formed():
    w = generate_world(Config().world, 0, np.random.default_rng(0), 0)
    est = TargetEstimate(w.evader_start.copy(), np.array([5.0, 0, 0]), 0.0)
    for name in ("cv", "bayes"):
        cfg = swarm_cfg(n=0, predictor=name)
        p = make_predictor(cfg)
        p.reset(w, list(w.goals))
        pr = p.update(est, 0.0)
        assert pr.trajectories.shape[0] == pr.n_hyp == len(pr.weights) == len(pr.valid)
        assert pr.weights.sum() == pytest.approx(1.0)
        assert np.allclose(pr.trajectories[:, 0, :2], est.pos[:2], atol=0.6)


def test_bayes_without_goal_list_gives_cv_plus_open_directions():
    cfg = swarm_cfg(n=0, density=0.1)
    w = generate_world(cfg.world, 0, np.random.default_rng(1), 1)
    p = make_predictor(cfg)
    p.reset(w, None)
    pr = p.update(TargetEstimate(w.evader_start.copy(), np.array([6.0, 0, 0]), 0.0), 0.0)
    assert pr.goal_probs is None and pr.n_hyp >= 2
    assert pr.weights[0] == pytest.approx(0.5 / pr.weights.sum() * 1.0, rel=1e-6) or pr.weights[0] > 0.4


def test_ade_fde_zero_for_perfect_prediction():
    traj = np.stack([np.linspace(0, 10, 11), np.zeros(11), np.zeros(11)], axis=1)
    pred = Prediction(traj[None], np.array([1.0]), 1.0, np.array([11]))
    e = prediction_errors(pred, traj, horizon=10.0)
    assert e["ade_top1"] == e["fde_top1"] == e["min_ade"] == e["min_fde"] == 0.0
    shifted = traj.copy()
    shifted[:, 1] += 2.0
    assert prediction_errors(pred, shifted, 10.0)["fde_top1"] == pytest.approx(2.0)


# ------------------------------------------------------------------ В2: прицеливание
def test_apollonius_point_is_reachable_and_on_path():
    traj = np.stack([10.0 * np.arange(21), np.full(21, 50.0), np.full(21, 10.0)], axis=1)  # 10 м/с, шаг 1 с
    pred = Prediction(traj[None], np.array([1.0]), 1.0, np.array([21]))
    p = np.array([50.0, 20.0, 10.0])
    q, t, ok = intercept_point(p, 8.5, pred, 0, 0.0)
    assert ok and q[1] == pytest.approx(50.0)
    assert np.linalg.norm(q - p) / 8.5 == pytest.approx(q[0] / 10.0, abs=0.05)  # приходят одновременно


def test_apollonius_infeasible_returns_closest_miss():
    traj = np.stack([10.0 * np.arange(11), np.zeros(11), np.full(11, 10.0)], axis=1)
    pred = Prediction(traj[None], np.array([1.0]), 1.0, np.array([11]))
    q, t, ok = intercept_point(np.array([0.0, 200.0, 10.0]), 5.0, pred, 0, 0.0)
    assert not ok


@pytest.mark.parametrize("name", ["pure_pursuit", "pn", "lead", "apollonius"])
def test_aim_strategies_return_finite_points(name):
    cfg = swarm_cfg(n=1)
    aim = make_aim(name, cfg)
    traj = np.stack([np.linspace(0, 100, 201), np.full(201, 50.0), np.full(201, 10.0)], axis=1)
    pred = Prediction(traj[None], np.array([1.0]), 0.5, np.array([201]))
    est = TargetEstimate(np.array([0.0, 50.0, 10.0]), np.array([10.0, 0, 0]), 0.0)
    d = AgentState(np.array([40.0, 20.0, 10.0]), np.array([3.0, 2.0, 0.0]))
    a = aim.aim(d, est, pred, Role("blocker", 0))
    assert np.all(np.isfinite(a)) and a.shape == (3,)


@pytest.mark.slow
def test_strategy_ordering_against_direct_evader():
    """Против прямого X без препятствий при v_P < v_E: Аполлоний >= ПН >= погоня по доле перехватов."""
    seeds = range(40)
    rates = {}
    for name in ("pure_pursuit", "pn", "apollonius"):
        cfg = swarm_cfg(
            n=4, predictor="cv", tracker=name, blocker=name, roles="none", n_trackers=4, nav="orca"
        )
        rates[name] = capture_rate(cfg, seeds)
    assert rates["apollonius"] >= rates["pn"] >= rates["pure_pursuit"], rates
    assert rates["apollonius"] > rates["pure_pursuit"], rates


# ------------------------------------------------------------------ В4: роли
def _obs(drone_pos, est_pos=(50.0, 50.0, 10.0), t=0.0):
    return SwarmObs(
        t,
        [AgentState(np.array(p, float), np.zeros(3)) for p in drone_pos],
        TargetEstimate(np.array(est_pos, float), np.array([5.0, 0, 0]), t),
    )


def _pred(weights):
    M = len(weights)
    T = 41
    trajs = np.zeros((M, T, 3))
    for m in range(M):  # веер траекторий из точки (50, 50)
        ang = (m - (M - 1) / 2) * 0.5
        s = np.linspace(0, 60, T)
        trajs[m] = np.stack([50 + s * np.cos(ang), 50 + s * np.sin(ang), np.full(T, 10.0)], axis=1)
    return Prediction(
        trajs, np.array(weights, float) / np.sum(weights), 0.5, np.full(M, T), None, np.arange(M)
    )


def test_roles_trackers_blockers_and_quotas():
    cfg = swarm_cfg(n=6, n_trackers=2)
    alloc = HungarianRoleAllocator(cfg)
    roles = alloc.assign(
        _obs([(10, 10, 10), (20, 80, 10), (80, 20, 10), (30, 50, 10), (60, 60, 10), (70, 40, 10)]),
        _pred([0.6, 0.3, 0.1]),
    )
    kinds = [r.kind for r in roles.values()]
    assert kinds.count("tracker") == 2 and kinds.count("blocker") == 4
    per_h = np.bincount([r.hypothesis for r in roles.values() if r.kind == "blocker"], minlength=3)
    assert (
        per_h[0] >= per_h[1] >= 1 and per_h[2] <= per_h[1]
    )  # ∝ весу, у слабой гипотезы может не быть блокера


def test_roles_no_flapping_on_noisy_weights():
    cfg = swarm_cfg(n=5, n_trackers=1)
    alloc = HungarianRoleAllocator(cfg)
    rng = np.random.default_rng(0)
    pos = [(20, 20, 10), (25, 70, 10), (70, 25, 10), (75, 75, 10), (45, 45, 10)]
    for k in range(40):
        w = np.array([0.5, 0.3, 0.2]) + rng.normal(0, 0.03, 3)
        alloc.assign(_obs(pos, t=k * 0.5), _pred(np.abs(w)))
    assert alloc.switches <= 3


def test_roles_rebalance_when_main_hypothesis_changes_and_drone_loss():
    cfg = swarm_cfg(n=5, n_trackers=1)
    alloc = HungarianRoleAllocator(cfg)
    pos = [(20, 20, 10), (25, 70, 10), (70, 25, 10), (75, 75, 10), (45, 45, 10)]
    r1 = alloc.assign(_obs(pos, t=0.0), _pred([0.8, 0.1, 0.1]))
    r2 = alloc.assign(_obs(pos, t=1.0), _pred([0.1, 0.1, 0.8]))
    c1 = np.bincount([r.hypothesis for r in r1.values() if r.kind == "blocker"], minlength=3)
    c2 = np.bincount([r.hypothesis for r in r2.values() if r.kind == "blocker"], minlength=3)
    assert c1.argmax() == 0 and c2.argmax() == 2
    obs = _obs(pos, t=2.0)
    obs.drones[2].alive = False
    r3 = alloc.assign(obs, _pred([0.1, 0.1, 0.8]))
    assert set(r3) == {0, 1, 3, 4}


# ------------------------------------------------------------------ В5: сборка
@pytest.mark.parametrize("predictor", ["cv", "bayes"])
@pytest.mark.parametrize(
    "tracker,blocker", [("pure_pursuit", "pure_pursuit"), ("pn", "pn"), ("lead", "apollonius")]
)
@pytest.mark.parametrize("nav", ["apf", "orca"])
def test_all_module_combinations_run(predictor, tracker, blocker, nav):
    cfg = swarm_cfg(n=4, density=0.05, predictor=predictor, tracker=tracker, blocker=blocker, nav=nav)
    cfg.game.t_max = 6.0
    g, ctrl, _ = run_episode(cfg, 0)
    assert g.outcome in (
        Outcome.ONGOING,
        Outcome.TIMEOUT,
        Outcome.CAPTURE,
        Outcome.BREAKTHROUGH,
        Outcome.CRASH,
    )
    assert np.all(np.isfinite(ctrl.aims))


def test_goals_unknown_mode_runs():
    cfg = swarm_cfg(n=4, density=0.05)
    cfg.env.goals_known = False
    cfg.game.t_max = 6.0
    g, ctrl, _ = run_episode(cfg, 1)
    assert ctrl.prediction.goal_probs is None


# ------------------------------------------------------------------ В6: теория
def _empty_world(start, goal, pursuers, r_goal=3.0):
    return World(
        np.array([200.0, 200.0, 30.0]),
        [],
        [Goal(np.array(goal, float), r_goal)],
        0,
        np.array(start, float),
        np.array(pursuers, float).reshape(-1, 3),
        10.0,
    )


def test_theory_simple_cases():
    start, goal = (20, 100, 10), (180, 100, 10)
    assert theory_intercept(start, goal, [(100, 100, 10)], 10, 8.5, 2.0, 3.0).intercept  # прямо на пути
    assert not theory_intercept(
        start, goal, [(20, 190, 10)], 10, 8.5, 2.0, 3.0
    ).intercept  # сбоку у старта: не догнать
    assert theory_intercept(start, goal, [(20, 100, 10)], 10, 8.5, 2.0, 3.0).intercept  # уже у старта X


def test_theory_matches_simulation_with_ideal_dynamics():
    """Аполлоний при идеальном наблюдении и мгновенных манёврах совпадает с теорией."""
    rng = np.random.default_rng(0)
    agree, checked = 0, 0
    for k in range(40):
        start = np.array([rng.uniform(15, 40), rng.uniform(30, 170), 10.0])
        goal = np.array([rng.uniform(160, 185), rng.uniform(30, 170), 10.0])
        pursuers = np.array([[rng.uniform(60, 150), rng.uniform(20, 180), 10.0] for _ in range(3)])
        th = theory_intercept(start, goal, pursuers, 10.0, 8.5, 2.0, 3.0)
        if abs(th.slack) < 2.0:  # пограничные случаи не сверяем
            continue
        cfg = swarm_cfg(
            n=3,
            predictor="cv",
            tracker="apollonius",
            blocker="apollonius",
            roles="none",
            n_trackers=3,
            nav="apf",
            ideal=True,
        )
        cfg.world.size = [200.0, 200.0, 30.0]
        cfg.game.t_max = 60.0
        cfg.swarm.controller.navigator.arrive_slow_radius = 0.0
        w = _empty_world(start, goal, pursuers)
        g, _, _ = run_episode(cfg, k, world=w)
        sim = g.outcome is Outcome.CAPTURE
        checked += 1
        agree += sim == th.intercept
    assert checked >= 15
    assert agree / checked >= 0.9, (agree, checked)
