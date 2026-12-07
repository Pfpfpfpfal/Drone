import csv
import json
from dataclasses import asdict

import numpy as np
import pytest
import yaml

from intercept.config import Config, ConfigError
from intercept.eval.benchmark import run_benchmark
from intercept.eval.dataset import load_dataset, make_dataset
from intercept.eval.episode import run_episode
from intercept.eval.statistics import bootstrap_mean, wilson
from intercept.swarm.prediction import prediction_errors
from intercept.swarm.types import Prediction


def test_intervals_cover_edges_and_bootstrap_is_reproducible():
    assert wilson(0, 10)[0] == pytest.approx(0)
    assert wilson(10, 10)[1] == pytest.approx(1)
    assert wilson(5, 10) == pytest.approx((0.23659, 0.76341), abs=1e-5)
    assert bootstrap_mean([], np.random.default_rng(0)) is None
    assert bootstrap_mean([3, 3], np.random.default_rng(0)) == (3, 3)
    a = bootstrap_mean([1, 2, 8, 10], np.random.default_rng(5))
    assert a == bootstrap_mean([1, 2, 8, 10], np.random.default_rng(5))
    with pytest.raises(ValueError):
        wilson(2, 1)


def test_prediction_errors_clips_truth_and_valid_forecasts():
    traj = np.zeros((2, 4, 3))
    traj[1, :, 0] = 2
    pred = Prediction(traj, np.array([0.3, 0.7]), 1, np.array([2, 4]))
    error = prediction_errors(pred, np.zeros((20, 3)), 20)
    assert error == {"ade_top1": 2, "fde_top1": 2, "min_ade": 0, "min_fde": 0}


def short_config(tmp_path):
    cfg = Config()
    cfg.world.density = 0
    cfg.swarm.n = 2
    cfg.swarm.controller.type = "classic"
    cfg.swarm.controller.predictor = "cv"
    cfg.swarm.controller.prediction.horizon = 1
    cfg.swarm.controller.prediction.dt = 0.1
    cfg.game.t_max = 0.4
    p = tmp_path / "base.yaml"
    p.write_text(yaml.safe_dump(asdict(cfg)))
    return cfg, p


def test_episode_writes_metrics_trajectory_and_reproducible_state(tmp_path):
    cfg, _ = short_config(tmp_path)
    a = run_episode(cfg, 7, tmp_path / "episode", metric_horizon=0.2, prediction_interval=0.1)
    b = run_episode(cfg, 7, metric_horizon=0.2, prediction_interval=0.1)
    assert a.rows == b.rows
    summary = json.loads((tmp_path / "episode/summary.json").read_text())
    assert summary["outcome"] == "timeout" and summary["time"] == pytest.approx(0.4)
    assert summary["lost_time"] == 0 and summary["capture_margin"] is None
    assert summary["step_seconds_mean"] > 0 and summary["prediction_samples"] >= 1
    assert summary["confident_at"] is None
    with (tmp_path / "episode/trajectory.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9 and float(rows[0]["t"]) == 0
    cfg.env.goals_known = False
    assert run_episode(cfg, 7).summary["confident_at"] is None


def test_losses_integrate_actual_terminal_time(tmp_path):
    cfg, _ = short_config(tmp_path)
    cfg.observation.type, cfg.observation.dropout = "noisy", 1
    result = run_episode(cfg, 0)
    assert result.summary["lost_time"] == pytest.approx(result.summary["time"])
    assert result.summary["longest_loss"] == pytest.approx(result.summary["time"])


def test_short_benchmark_sequential_equals_processes(tmp_path):
    _, base = short_config(tmp_path)
    p = tmp_path / "benchmark.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "strategies": [base.name],
                "speed_ratios": [0.8],
                "swarm_sizes": [2],
                "densities": [0.0],
                "evader_policies": ["direct"],
                "seeds": [1, 2],
                "bootstrap_samples": 50,
            }
        )
    )
    a = run_benchmark(p, tmp_path / "serial", 1)
    b = run_benchmark(p, tmp_path / "parallel", 2)
    for one, two in zip(a[0]["episodes"], b[0]["episodes"], strict=True):
        for key in one:
            if not key.startswith("step_seconds"):
                assert one[key] == two[key]
    assert a[0]["capture_ci"] == b[0]["capture_ci"]
    assert (tmp_path / "parallel/results.md").is_file()
    assert (tmp_path / "parallel/comparison_0000.png").stat().st_size > 100
    for seed in (1, 2):
        assert (tmp_path / f"parallel/cell_0000/seed_{seed}/trajectory.csv").is_file()
    p.write_text("seeds: [1, 1]")
    with pytest.raises(ConfigError, match="benchmark.seeds"):
        run_benchmark(p, tmp_path / "bad", 1)


def test_dataset_split_by_map_and_lazy_npz_reproducibility(tmp_path):
    _, base = short_config(tmp_path)
    p = tmp_path / "dataset.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "base_config": base.name,
                "maps": 3,
                "episodes_per_map": 6,
                "densities": [0.0],
                "swarm_sizes": [0, 2],
                "split": [0.34, 0.33, 0.33],
                "raster_size": 8,
                "sample_dt": 0.1,
            }
        )
    )
    one, two = tmp_path / "data1", tmp_path / "data2"
    make_dataset(p, one, 1)
    make_dataset(p, two, 2)
    first, second = load_dataset(one), load_dataset(two)
    assert len(first) == len(second) == 18
    seen = []
    for split in ("train", "val", "test"):
        ds = load_dataset(one, split)
        assert len(ds) == 6
        seen.append({e["map_id"] for e in ds.entries})
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    assert {e["policy"] for e in first.entries} == {"direct", "deceptive", "evasive"}
    assert {e["swarm_size"] for e in first.entries} == {0, 2}
    for index in range(len(first)):
        a, b = first[index], second[index]
        for key in a:
            if key == "metadata":
                assert a[key] == b[key]
            else:
                assert np.array_equal(a[key], b[key])
        assert a["raster"].shape == (len(a["t"]), 8, 8)
        assert a["trajectory"].shape == (len(a["t"]), 3)
        assert 0 <= a["true_goal"] < len(a["goals"])
    with pytest.raises(ConfigError, match="должен быть пустым"):
        make_dataset(p, one, 1)


def test_confidence_time_and_no_truncated_future_in_prediction_metrics(tmp_path):
    from intercept.core.types import Outcome
    from intercept.envs.game import Game
    from intercept.eval.episode import EpisodeRecorder
    from intercept.world.generator import generate_world

    cfg, _ = short_config(tmp_path)
    world = generate_world(cfg.world, 2, np.random.default_rng(0), 0)
    game = Game.from_config(world, cfg)
    recorder = EpisodeRecorder(cfg, 0, world, prediction_interval=0.5, metric_horizon=1)
    p0 = game.evader.pos.copy()
    for t, probability in [(0, 0.7), (0.5, 0.9), (1.0, 0.99)]:
        game.t = t
        game.evader.pos = p0 + np.array([t, 0, 0])
        probs = np.full(world.n_goals, (1 - probability) / (world.n_goals - 1))
        probs[world.goal_true] = probability
        trajectory = game.evader.pos + np.array([[0, 0, 0], [1, 0, 0]])
        prediction = Prediction(trajectory[None], np.ones(1), 1, np.array([2]), probs)
        recorder.record(game, game.swarm_obs(), prediction)
    game.outcome = Outcome.TIMEOUT
    result = recorder.finish(game)
    assert result.summary["confident_at"] == 0.5
    assert result.summary["prediction_samples"] == 1
    assert result.summary["ade_top1"] == result.summary["fde_top1"] == 0


def test_malformed_experiment_yaml_names_file(tmp_path):
    p = tmp_path / "broken.yaml"
    p.write_text("strategies: [")
    with pytest.raises(ConfigError, match="broken.yaml.*YAML"):
        run_benchmark(p, tmp_path / "unused", 1)
    with pytest.raises(ConfigError, match="broken.yaml.*YAML"):
        make_dataset(p, tmp_path / "unused", 1)
