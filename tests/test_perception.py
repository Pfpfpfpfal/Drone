import numpy as np
import pytest

from intercept.config import ConfigError, ObservationConfig, config_from_dict
from intercept.core.geometry import Box
from intercept.core.types import AgentState, Goal
from intercept.envs.game import Game
from intercept.perception import KalmanTracker, Measurement, NoisyObservation, PerfectObservation
from intercept.world.world import World


def scene():
    return World(
        np.array([100.0, 100.0, 30.0]),
        [],
        [Goal(np.array([90.0, 50.0, 10.0]), 3)],
        0,
        np.array([10.0, 50.0, 10.0]),
        np.array([[30.0, 50.0, 10.0]]),
    )


def test_perfect_and_noisy_observation_reproducibility():
    w = scene()
    target = AgentState(w.evader_start, np.array([2.0, 0, 0]))
    drones = [AgentState(w.pursuer_starts[0])]
    perfect = PerfectObservation()
    perfect.reset(w, np.random.default_rng(1))
    assert np.array_equal(perfect.observe(target, [], 0)[0].pos, target.pos)
    outputs = []
    for _ in range(2):
        sensor = NoisyObservation(ObservationConfig(delay=0.2))
        sensor.reset(w, np.random.default_rng(7))
        assert sensor.observe(target, drones, 0) == []
        batch = sensor.observe(target, drones, 0.2)
        assert len(batch) == 1 and batch[0].t == 0
        outputs.append(batch[0].pos)
    assert np.array_equal(*outputs)


@pytest.mark.parametrize("reason", ["range", "fov", "dead", "dropout", "occlusion"])
def test_sensor_visibility_constraints(reason):
    w, c = scene(), ObservationConfig(position_std=0)
    target = AgentState(w.evader_start)
    drone = AgentState(w.pursuer_starts[0], np.array([1.0, 0, 0]))
    if reason == "range":
        c.max_range = 5
    elif reason == "fov":
        c.fov_deg = 90
    elif reason == "dead":
        drone.alive = False
    elif reason == "dropout":
        c.dropout = 1
    else:
        w.obstacles.append(Box(np.array([20.0, 50.0, 10.0]), np.array([2.0, 4.0, 20.0]), 0))
    sensor = NoisyObservation(c)
    sensor.reset(w, np.random.default_rng(0))
    assert sensor.observe(target, [drone], 0) == []
    if reason == "occlusion":
        target.pos = np.array([10.0, 60.0, 10.0])
        assert len(sensor.observe(target, [drone], 0.1)) == 1


@pytest.mark.parametrize("model", ["cv", "ca"])
def test_kalman_fuses_noisy_drones_and_coasts_through_occlusion(model):
    c = ObservationConfig(tracker=model, position_std=1, process_std=0.05)
    tracker = KalmanTracker(c)
    p0, velocity = np.array([10.0, 20.0, 10.0]), np.array([2.0, -1.0, 0.0])
    tracker.reset(p0)
    rng = np.random.default_rng(3)
    errors = []
    for j in range(300):
        t = j * 0.05
        truth = p0 + velocity * t
        batch = [Measurement(truth + rng.normal(0, 1, 3), t, np.eye(3), i) for i in range(4)]
        est = tracker.update(batch, t)
        if j > 50:
            errors.append(np.linalg.norm(est.pos - truth))
    assert np.sqrt(np.mean(np.square(errors))) < 0.5
    covariance = tracker.covariance(t).trace()
    est = tracker.update([], t + 1)
    assert not est.visible
    assert np.linalg.norm(est.pos - (p0 + velocity * (t + 1))) < 0.5
    assert tracker.covariance(t + 1).trace() > covariance


def test_delay_uses_measurement_time_and_never_true_velocity():
    tracker = KalmanTracker(ObservationConfig(process_std=0.01))
    tracker.reset(np.zeros(3))
    for j in range(100):
        t = j * 0.1
        estimate = tracker.update([Measurement(np.array([2 * t, 0.0, 0.0]), t, np.eye(3) * 0.01, 0)], t + 0.5)
    assert estimate.pos[0] == pytest.approx(2 * (t + 0.5), abs=0.03)
    assert estimate.vel[0] == pytest.approx(2, abs=0.03)


def test_game_caches_observation_and_reset_replays_noise():
    cfg = config_from_dict({"observation": {"type": "noisy"}})
    g = Game.from_config(scene(), cfg)
    one = g.swarm_obs().estimate
    assert g.swarm_obs().estimate is one
    g.reset()
    assert np.array_equal(g.swarm_obs().estimate.pos, one.pos)
    cfg.observation.dropout = 1
    g = Game.from_config(scene(), cfg)
    g.evader.pos += 20
    g.evader.vel[:] = 99  # недоступная датчикам истина не должна попасть в prior
    est = g.swarm_obs().estimate
    assert not est.visible and np.array_equal(est.vel, np.zeros(3))
    assert np.array_equal(est.pos, g.world.evader_start)


@pytest.mark.parametrize(
    "field,value",
    [
        ("position_std", -1),
        ("delay", -1),
        ("fov_deg", 361),
        ("max_range", 0),
        ("dropout", 1.1),
        ("tracker", "bad"),
    ],
)
def test_observation_config_validation(field, value):
    with pytest.raises(ConfigError, match="observation." + field):
        config_from_dict({"observation": {field: value}})
