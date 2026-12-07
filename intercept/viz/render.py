"""Отрисовка эпизода (вид сверху) в pygame-поверхность / RGB-массив.

Рендерер работает на внеэкранной поверхности и не требует дисплея; окно (`live.py`)
и запись видео (`record.py`) используют один и тот же кадр.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pygame

from ..config import VizConfig
from ..core.geometry import Cylinder
from ..world.world import World

BG = (245, 245, 240)
OBST = (120, 125, 135)
OBST_LOW = (190, 192, 198)
EVADER = (214, 48, 49)
PURSUER = (9, 132, 227)
DEAD = (150, 150, 150)
GOAL = (60, 60, 60)
GOAL_TRUE = (0, 160, 90)
HYP = (253, 150, 0)
AIM = (0, 90, 160)
TEXT = (30, 30, 30)


@dataclass
class Overlay:
    """Необязательные подсказки поверх кадра (заполняют стратегии блока В)."""

    aim_points: np.ndarray | None = None  # (N, 3) точки прицеливания перехватчиков
    roles: list[str] | None = None  # метки ролей, по одной на дрон
    hypotheses: list[tuple[np.ndarray, float]] | None = None  # (траектория (T, 3), вес)
    evader_path: np.ndarray | None = None  # (n, 3) запланированный путь X (отладка)


class Trails:
    """История положений для следов и итогового графика."""

    def __init__(self, maxlen: int | None = 400):
        self.maxlen = maxlen
        self.evader: deque = deque(maxlen=maxlen)
        self.pursuers: list[deque] = []

    def push(self, game) -> None:
        self.evader.append(game.evader.pos.copy())
        while len(self.pursuers) < len(game.pursuers):
            self.pursuers.append(deque(maxlen=self.maxlen))
        for tr, p in zip(self.pursuers, game.pursuers, strict=False):
            if p.alive:
                tr.append(p.pos.copy())


@dataclass
class Renderer:
    world: World
    cfg: VizConfig = field(default_factory=VizConfig)

    def __post_init__(self):
        pygame.font.init()
        self.ppm = self.cfg.pixels_per_meter
        self.w = int(self.world.size[0] * self.ppm)
        self.h = int(self.world.size[1] * self.ppm)
        self.font = pygame.font.SysFont(None, 20)
        self.surface = pygame.Surface((self.w, self.h))
        self._static = self._draw_static()

    # --- координаты: x вправо, y вверх
    def px(self, p) -> tuple[int, int]:
        return int(p[0] * self.ppm), int(self.h - p[1] * self.ppm)

    def _draw_static(self) -> pygame.Surface:
        s = pygame.Surface((self.w, self.h))
        s.fill(BG)
        z = self.world.flight_z
        for o in self.world.obstacles:
            low = o.center[2] + (o.height if isinstance(o, Cylinder) else o.size[2]) / 2 < z
            col = OBST_LOW if low else OBST
            if isinstance(o, Cylinder):
                pygame.draw.circle(s, col, self.px(o.center), max(int(o.radius * self.ppm), 1))
            else:
                hx, hy = o.size[0] / 2, o.size[1] / 2
                c, sn = np.cos(o.yaw), np.sin(o.yaw)
                pts = [
                    self.px(o.center[:2] + np.array([c * x - sn * y, sn * x + c * y]))
                    for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
                ]
                pygame.draw.polygon(s, col, pts)
        for k, g in enumerate(self.world.goals):
            true = self.cfg.show_true_goal and k == self.world.goal_true
            col = GOAL_TRUE if true else GOAL
            pygame.draw.circle(s, col, self.px(g.pos), int(g.radius * self.ppm), 2)
            pygame.draw.circle(s, col, self.px(g.pos), 3)
            s.blit(self.font.render(f"G{k + 1}", True, col), (self.px(g.pos)[0] + 6, self.px(g.pos)[1] - 18))
        pygame.draw.rect(s, TEXT, s.get_rect(), 2)
        return s

    def frame(self, game, trails: Trails | None = None, overlay: Overlay | None = None) -> np.ndarray:
        """Кадр (H, W, 3) uint8."""
        surf = self.surface
        surf.blit(self._static, (0, 0))
        if trails is not None:
            if len(trails.evader) > 1:
                pygame.draw.lines(surf, (240, 150, 150), False, [self.px(p) for p in trails.evader], 2)
            for tr in trails.pursuers:
                if len(tr) > 1:
                    pygame.draw.lines(surf, (150, 195, 235), False, [self.px(p) for p in tr], 1)
        if overlay is not None and overlay.hypotheses:
            layer = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
            for pts, wgt in overlay.hypotheses:
                if len(pts) > 1:
                    pygame.draw.lines(layer, (*HYP, int(60 + 195 * wgt)), False, [self.px(p) for p in pts], 3)
            surf.blit(layer, (0, 0))
        if overlay is not None and overlay.evader_path is not None and len(overlay.evader_path) > 1:
            pygame.draw.lines(surf, (200, 120, 120), False, [self.px(p) for p in overlay.evader_path], 1)
        for i, p in enumerate(game.pursuers):
            c = self.px(p.pos)
            if p.alive:
                pygame.draw.circle(surf, PURSUER, c, 6)
                pygame.draw.circle(surf, PURSUER, c, int(game.cfg.r_capture * self.ppm), 1)
            else:
                pygame.draw.line(surf, DEAD, (c[0] - 5, c[1] - 5), (c[0] + 5, c[1] + 5), 2)
                pygame.draw.line(surf, DEAD, (c[0] - 5, c[1] + 5), (c[0] + 5, c[1] - 5), 2)
            if overlay is not None and p.alive:
                if overlay.aim_points is not None:
                    a = self.px(overlay.aim_points[i])
                    pygame.draw.line(surf, AIM, c, a, 1)
                    pygame.draw.line(surf, AIM, (a[0] - 4, a[1]), (a[0] + 4, a[1]), 2)
                    pygame.draw.line(surf, AIM, (a[0], a[1] - 4), (a[0], a[1] + 4), 2)
                if overlay.roles is not None:
                    surf.blit(self.font.render(overlay.roles[i], True, PURSUER), (c[0] + 7, c[1] - 14))
        pygame.draw.circle(surf, EVADER, self.px(game.evader.pos), 7)
        alive = int(sum(p.alive for p in game.pursuers))
        # шрифт pygame по умолчанию без кириллицы — подписи на кадре латиницей
        txt = f"t = {game.t:5.1f} s   pursuers: {alive}/{len(game.pursuers)}   {game.outcome.value}"
        surf.blit(self.font.render(txt, True, TEXT), (8, 6))
        return np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2)).copy()
