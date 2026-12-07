"""Наблюдение роя: идеальная истина или датчики + Калман."""

from ..config import ObservationConfig
from ..swarm.types import TargetEstimate
from .observation import Measurement, NoisyObservation, ObservationModel, PerfectObservation
from .tracker import KalmanTracker

__all__ = [
    "Measurement",
    "ObservationModel",
    "PerfectObservation",
    "NoisyObservation",
    "KalmanTracker",
    "Perception",
]


class Perception:
    def __init__(self, cfg: ObservationConfig):
        self.cfg = cfg
        self.sensor = PerfectObservation() if cfg.type == "perfect" else NoisyObservation(cfg)
        self.tracker = KalmanTracker(cfg)

    def reset(self, world, rng):
        self.sensor.reset(world, rng)
        # Старт X — публичный prior сценария; будущая истина фильтру не передаётся.
        self.tracker.reset(world.evader_start)
        self.cached = None

    def estimate(self, target, drones, t):
        if self.cached is not None and self.cached.t == t:
            return self.cached
        if self.cfg.type == "perfect":
            est = TargetEstimate(target.pos.copy(), target.vel.copy(), t)
        else:
            est = self.tracker.update(self.sensor.observe(target, drones, t), t)
        self.cached = est
        return est
