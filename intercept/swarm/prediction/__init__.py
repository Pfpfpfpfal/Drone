from ...config import Config
from .bayes import BayesianGoalPredictor
from .cv import ConstantVelocityPredictor
from .metrics import prediction_errors


def make_predictor(cfg: Config):
    if cfg.swarm.controller.predictor == "cv":
        return ConstantVelocityPredictor(cfg)
    return BayesianGoalPredictor(cfg)


__all__ = ["BayesianGoalPredictor", "ConstantVelocityPredictor", "make_predictor", "prediction_errors"]
