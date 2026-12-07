from pathlib import Path

import pytest
import yaml

from intercept.config import ConfigError, config_from_dict, load_config

ROOT = Path(__file__).resolve().parent.parent


def test_demo_config_loads():
    cfg = load_config(ROOT / "configs" / "demo.yaml")
    assert cfg.world.n_goals == 3 and cfg.swarm.n == 4
    assert cfg.evader.dynamics.v_max == 10.0


def test_all_repo_configs_load():
    for p in (ROOT / "configs").glob("*.yaml"):
        if p.stem.startswith("benchmark"):
            from intercept.config import _from_dict
            from intercept.eval.benchmark import BenchmarkConfig

            _from_dict(BenchmarkConfig, yaml.safe_load(p.read_text()), "benchmark")
        elif p.stem == "dataset":
            from intercept.config import _from_dict
            from intercept.eval.dataset import DatasetConfig

            _from_dict(DatasetConfig, yaml.safe_load(p.read_text()), "dataset")
        else:
            load_config(p)


def test_unknown_field_names_field_and_suggests():
    with pytest.raises(ConfigError, match=r"world\.densty.*density"):
        config_from_dict({"world": {"densty": 0.1}})


def test_wrong_type_names_field():
    with pytest.raises(ConfigError, match=r"world\.density.*число"):
        config_from_dict({"world": {"density": "много"}})
    with pytest.raises(ConfigError, match=r"swarm\.n.*целое"):
        config_from_dict({"swarm": {"n": 2.5}})


def test_range_validation_names_field():
    with pytest.raises(ConfigError, match=r"world\.density"):
        config_from_dict({"world": {"density": 0.9}})
    with pytest.raises(ConfigError, match=r"evader\.dynamics\.v_max"):
        config_from_dict({"evader": {"dynamics": {"v_max": -1}}})
    with pytest.raises(ConfigError, match=r"game\.r_capture"):
        config_from_dict({"game": {"r_capture": 0.5}})


def test_list_items_and_nested_error_path():
    with pytest.raises(ConfigError, match=r"game\.failures\[0\]\.time"):
        config_from_dict({"game": {"failures": [{"drone": 0, "time": "x"}]}})
    cfg = config_from_dict({"game": {"failures": [{"drone": 1, "time": 5}]}})
    assert cfg.game.failures[0].drone == 1


def test_bad_yaml_file_error_mentions_file(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("world:\n  n_goals: много\n")
    with pytest.raises(ConfigError, match=r"bad\.yaml.*world\.n_goals"):
        load_config(p)


def test_evader_subconfigs_validated():
    with pytest.raises(ConfigError, match=r"evader\.policy"):
        config_from_dict({"evader": {"policy": "smart"}})
    with pytest.raises(ConfigError, match=r"evader\.deceptive\.mode"):
        config_from_dict({"evader": {"deceptive": {"mode": "x"}}})
    with pytest.raises(ConfigError, match=r"evader\.evasive\.r_evade"):
        config_from_dict({"evader": {"evasive": {"r_evade": 0}}})
    with pytest.raises(ConfigError, match=r"evader\.style_randomization\.speed_frac"):
        config_from_dict({"evader": {"style_randomization": {"speed_frac": [1.0, 0.5]}}})
    cfg = config_from_dict({"evader": {"policy": "evasive", "style_randomization": {"enabled": True}}})
    assert cfg.evader.style_randomization.enabled


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_config_rejected(value):
    with pytest.raises(ConfigError, match="observation.position_std.*конечное"):
        config_from_dict({"observation": {"position_std": value}})
