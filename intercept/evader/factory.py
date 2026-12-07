from __future__ import annotations

from ..config import Config
from .base import EvaderPolicy
from .deceptive import DeceptiveEvader
from .direct import DirectEvader
from .evasive import EvasiveEvader


def make_evader(cfg: Config) -> EvaderPolicy:
    """Политика X по `cfg.evader.policy`."""
    name = cfg.evader.policy
    if name == "direct":
        return DirectEvader(cfg)
    if name == "deceptive":
        return DeceptiveEvader(cfg)
    if name == "evasive":
        base = DirectEvader if cfg.evader.evasive.base == "direct" else DeceptiveEvader
        return EvasiveEvader(cfg, base)
    raise ValueError(f"неизвестная политика X: {name}")
