"""Живое окно pygame."""

from __future__ import annotations

import numpy as np
import pygame

from .render import Overlay, Renderer, Trails


class LiveViewer:
    def __init__(self, renderer: Renderer, fps: float = 20):
        pygame.display.init()
        self.r = renderer
        self.fps = fps
        self.screen = pygame.display.set_mode((renderer.w, renderer.h))
        pygame.display.set_caption("intercept")
        self.clock = pygame.time.Clock()
        self.paused = False

    def show(self, game, trails: Trails, overlay: Overlay | None = None) -> bool:
        """Нарисовать кадр; False — окно закрыто (Esc / крестик). Пробел — пауза."""
        frame = self.r.frame(game, trails, overlay)
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    return False
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                    self.paused = not self.paused
            self.screen.blit(pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2))), (0, 0))
            pygame.display.flip()
            self.clock.tick(self.fps)
            if not self.paused:
                return True

    def close(self) -> None:
        pygame.display.quit()
