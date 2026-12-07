"""Б4: случайный стиль полёта X на эпизод и коррелированный шум."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import StyleConfig


@dataclass(frozen=True)
class Style:
    speed: float  # доля от v_max
    lookahead: float  # м
    heading_noise: float  # СКО, рад
    speed_noise: float  # СКО, доля


def sample_style(cfg: StyleConfig, base_lookahead: float, rng: np.random.Generator) -> Style:
    if not cfg.enabled:
        return Style(1.0, base_lookahead, 0.0, 0.0)
    return Style(
        speed=float(rng.uniform(*cfg.speed_frac)),
        lookahead=float(rng.uniform(*cfg.lookahead)),
        heading_noise=float(rng.uniform(*cfg.heading_noise)),
        speed_noise=float(rng.uniform(*cfg.speed_noise)),
    )


class NoiseProcess:
    """Процесс Орнштейна—Уленбека со стационарным СКО `sigma` и временем корреляции `tau`."""

    def __init__(self, sigma: float, tau: float, dt: float, rng: np.random.Generator):
        self.sigma, self.rng = sigma, rng
        self.a = 1.0 - dt / tau
        self.b = sigma * np.sqrt(2 * dt / tau)
        self.x = float(rng.normal(0, sigma)) if sigma > 0 else 0.0

    def step(self) -> float:
        if self.sigma <= 0:
            return 0.0
        self.x = self.a * self.x + self.b * float(self.rng.normal())
        return self.x
